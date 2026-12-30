"""Offline response framing, bounded input and lifecycle tests."""
import io,json,os,sys,unittest
from types import SimpleNamespace
from unittest.mock import patch
from ask import CONTROLLER
from delivery import InputLines,record,checked_result,finish,connection,live_session

TOK=SimpleNamespace(decode=lambda ids,**kw:str(ids))
ROW='AIOS INFER\nINFER_US 4\nAIOS IDS 1 2\nAIOS ROWCHECK 9\n'
JOB=('abc',2,None)


class Delivery(unittest.TestCase):
    def test_one_at_a_time(self):
        source=io.StringIO(ROW+ROW+'AIOS DONE\n')
        for n in (1,2):
            self.assertEqual(record(source,[JOB],TOK,10)[0]['ids'],[1,2])
            self.assertEqual(source.tell(),n*len(ROW))
        finish(source)

    def test_fail_closed(self):
        for text in [ROW[:-1],ROW.replace('1 2','1 20'),ROW.replace('1 2','1'),
                     ROW.replace('INFER_US','bad'),ROW.replace('ROWCHECK 9','ROWCHECK 4294967296'),
                     ROW.replace('1 2','3 3 4')]:
            with self.assertRaises(ValueError):
                record(io.StringIO(text),[JOB],TOK,10)
        for text in ('','AIOS DONE\nextra\n'):
            with self.assertRaises(ValueError):
                finish(io.StringIO(text))
        with self.assertRaises(ValueError):
            checked_result(('q',3,1),[1,2],TOK,10)
        with self.assertRaises(ValueError):
            record(io.StringIO(ROW+'AIOS VERIFY 1 0 0 0 1\n'),[JOB],TOK,10,True)
        verified=record(io.StringIO(ROW+'AIOS VERIFY 1 0 0 0 1\n'),[('q',8,2)],TOK,10,True)
        self.assertEqual(verified[0]['verification']['discarded_rows'],3)

    def test_group(self):
        text=ROW.split('IDS')[0]+'IDS 1 2 3 4 5 6 7 8\n'
        for i in range(4):
            text+=f'AIOS LANE {i} 2 0\nAIOS ROWCHECK 42\n'
        self.assertEqual([r['ids'] for r in record(io.StringIO(text),[JOB]*4,TOK,10)],
                         [[1,2],[3,4],[5,6],[7,8]])
        with self.assertRaises(ValueError):
            record(io.StringIO(text.replace('3 2 0','3 2 1')),[JOB]*4,TOK,10)

    def test_partial_frame_survives_idle(self):
        r,w=os.pipe()
        try:
            stream=InputLines(r)
            os.write(w,b'a\nb\nxy')
            self.assertEqual(stream.read(),b'a\n')
            self.assertEqual(stream.read(.01),b'b\n')
            self.assertIsNone(stream.read(.01))
            self.assertTrue(stream.has_more())
            os.write(w,b'z\n')
            self.assertEqual(stream.read(),b'xyz\n')
            self.assertFalse(stream.has_more())
        finally:
            os.close(r)
            os.close(w)

    def test_exit_failure_after_done(self):
        with self.assertRaisesRegex(ValueError,'remote session failed'):
            with connection([sys.executable,'-c','print("AIOS DONE");exit(2)'],[]) as proc:
                finish(proc.stdout)

    def test_live_limit(self):
        for extra in (False,True):
            r,w=os.pipe()
            try:
                os.write(w,b'a\n'*(31+int(extra)))
                # The producer stays open even at the limit.
                command=[sys.executable,'-c',
                         'import sys; sys.stdin.readline(); print('+repr(ROW*31+'AIOS DONE')+',flush=True);sys.stdin.read()']
                with patch('delivery.emit') as emit:
                    def run():
                        live_session(command,InputLines(r),lambda _: (JOB,'2'),TOK,10,False,False)
                    if extra:
                        with self.assertRaisesRegex(ValueError,'exceeds'):
                            run()
                    else:
                        run()
                    self.assertEqual(emit.call_count,31)
            finally:
                os.close(r)
                os.close(w)

    def test_restore_on_exception(self):
        state=dict(boot='virtio4',running=False)
        def qm(cmd,**kwargs):
            action=cmd[1]
            if action=='config':
                return ('name: aios-baremetal\nboot: order='+state['boot']+
                        '\nserial0: socket\ncores: 4\nkvm: 1\nvirtio7: local-lvm:vm-107-disk-8,size=1202M')
            if action=='status':
                return 'status: running' if state['running'] else 'status: stopped'
            if action=='set':
                state['boot']=cmd[-1].split('=')[1]
            else:
                state['running']=action=='start'
            return ''
        def fail(*args,**kwargs):
            self.assertTrue(state['running'])
            self.assertEqual(state['boot'],'virtio7')
            raise BrokenPipeError
        header=json.dumps([['1 1 4294967295 2'],False,False,False,False,True])
        with patch('subprocess.check_output',qm),patch('sys.argv',['test','107']),patch('sys.stdin',io.StringIO(header)):
            with self.assertRaises(BrokenPipeError):
                exec(CONTROLLER,dict(sys=sys,Path=__import__('pathlib').Path,exchange=fail))
        self.assertEqual(state,dict(boot='virtio4',running=False))


if __name__=='__main__':
    unittest.main()
