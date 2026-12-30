"""Structural eligibility of block skipping, independent of any real checkpoint."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'freestanding'),str(root/'graph')]
from draft_blocks import find_blocks,render_draft
from ir import Value


def fixture():
    shape=(1,1,16)
    calls=[]
    pairs={}
    def emit(op,*args):
        result=Value(len(calls),shape,'float32')
        calls.append((op,args,result,None))
        return result
    h=emit('embedding')
    for _ in range(3):
        x=emit('rms_scale',h)
        k=emit('index_copy',x)
        v=emit('index_copy',x)
        pairs[k.slot]=100+k.slot
        pairs[v.slot]=100+v.slot
        scores=emit('cache_scores',x,k)
        values=emit('cache_values',scores,v)
        h=emit('add',h,values)
    head=Value(90,(1024,16),'float32')
    emit('linear',emit('rms_scale',h),head)
    return SimpleNamespace(calls=calls,constants={90}),pairs


class DraftBlocks(unittest.TestCase):
    def test_boundaries(self):
        g,pairs=fixture()
        self.assertEqual([(a,b) for a,b,_,_ in find_blocks(g,pairs)],[(1,7),(7,13),(13,19)])

    def test_crossing(self):
        g,pairs=fixture()
        op,args,y,_=g.calls[10]
        g.calls[10]=(op,(g.calls[1][2],args[1]),y,None)
        with self.assertRaisesRegex(ValueError,'extra live value'):
            find_blocks(g,pairs)

    def test_missing_bank(self):
        g,pairs=fixture()
        pairs.popitem()
        with self.assertRaisesRegex(ValueError,'cache grouping'):
            find_blocks(g,pairs)

    def test_fixed_projection(self):
        g,_=fixture()
        x,w=g.calls[-1][1]
        slots={x.slot:{},w.slot:{'storage':'bf16'}}
        def emit():
            return render_draft(g,{'slots':slots},None,None,lambda v:v.slot,fixed=True)
        with self.assertRaisesRegex(ValueError,'too few vocabulary'):
            emit()
        wide=Value(w.slot,(16384,16),'float32')
        g.calls[-1]=('linear',(x,wide),g.calls[-1][2],None)
        lines='\n'.join(emit())
        self.assertIn('evaluate(m,err,false)',lines)
        self.assertNotIn('AIOS_DRAFT_SCREEN',lines)
        slots[x.slot]['persistent']=True
        with self.assertRaisesRegex(ValueError,'single scratch'):
            emit()
        slots[x.slot].clear()
        slots[w.slot]['storage']='float32'
        with self.assertRaisesRegex(ValueError,'draft matrix'):
            emit()

    def test_dynamic_head(self):
        g,pairs=fixture()
        g.constants.clear()
        with self.assertRaisesRegex(ValueError,'static unbiased'):
            find_blocks(g,pairs)


if __name__=='__main__':
    unittest.main()
