"""Ensure the cache rewrite only fires on the proven single-consumer pattern."""
from pathlib import Path
import sys
import unittest

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'freestanding'),str(root/'graph')]
from ir import Graph
from cache_views import lower_cache_views
from prompt_tiles import verify_tile


def fixture(group):
    g=Graph()
    w,capacity,banks=16,7,2
    heads=group*banks
    state=(1,banks,capacity,w)
    key,value=[g.input(s,state,'float32') for s in ('k','v')]
    pos=g.input('position',(1,),'int64')
    mask=g.input('mask',(1,1,1,capacity),'float32')
    scale=g.input('scale',(),'float32')
    row=g.input('row',(1,banks,1,w),'float32')
    q=g.input('q',(1,heads,1,w),'float32')
    k,v=[g.emit('index_copy',[s,pos,row],state,None) for s in (key,value)]
    pairs={k.slot:key.slot,v.slot:value.slot}
    if group>1:
        k,v=[g.emit('expand',[x.view((1,banks,1,capacity,w))],
                    (1,banks,group,capacity,w),None).view((1,heads,capacity,w)) for x in (k,v)]
    t=g.emit('transpose',[k],(1,heads,w,capacity),None,axes=(0,1,3,2))
    shape=(1,heads,1,capacity)
    a=g.emit('matmul',[q,t],shape,None)
    a=g.emit('mul',[a,scale],shape,None)
    a=g.emit('add',[a,mask],shape,None)
    a=g.emit('softmax',[a],shape,None,axis=3)
    g.outputs['o']=g.emit('matmul',[a,v],q.shape,None)
    return g,pairs


class Views(unittest.TestCase):
    def test_grouped_and_plain(self):
        for group in (1,2,3):
            g,pairs=fixture(group)
            out=lower_cache_views(g,pairs)
            self.assertEqual([x[0] for x in out.calls],['index_copy','index_copy','cache_scores',
                                                        'mul','add','softmax','cache_values'])
            self.assertEqual(out.outputs['o'].shape,g.outputs['o'].shape)

    def test_tile_requires_bounded_reads(self):
        for group in (1,2,3):
            g,pairs=fixture(group)
            with self.assertRaisesRegex(ValueError,'unbounded'):
                verify_tile(g,pairs)
            out=lower_cache_views(g,pairs)
            updated={y.slot:args[0].slot for op,args,y,_ in out.calls if op=='index_copy'}
            verify_tile(out,updated)
            op,(q,k,_),y,code=out.calls[2]
            out.calls[2]=(op,(q,k,out.inputs['mask']),y,code)
            with self.assertRaisesRegex(ValueError,'unbounded'):
                verify_tile(out,updated)
            with self.assertRaisesRegex(ValueError,'unpaired'):
                verify_tile(out,{})

    def test_reject(self):
        for group in (1,2):
            for mode in ('axis','unproven','reuse','mask','permutation'):
                g,pairs=fixture(group)
                if mode=='axis':
                    g.attrs[g.calls[-2][2].slot]['axis']=2
                elif mode=='unproven':
                    pairs.clear()
                elif mode=='reuse':
                    g.outputs['also']=g.calls[-6][2]
                elif mode=='mask':
                    g.inputs['mask']=g.input('other',g.inputs['mask'].shape,'float32')
                else:
                    g.attrs[g.calls[-6][2].slot]['axes']=(0,1,2,3)
                self.assertIs(lower_cache_views(g,pairs),g)

if __name__=='__main__':
    unittest.main()
