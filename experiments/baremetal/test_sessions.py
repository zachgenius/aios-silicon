"""Local protocol and input regression tests. No SSH, tokenizer or model required."""
import contextlib,io,json,socket,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from ask import frames,requests,unpack_groups,CONTROLLER
from com1 import exchange
from review_sessions import parse


class SessionTests(unittest.TestCase):
    def test_mixed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'q.jsonl'
            p.write_text('{"prompt":"a","tokens":1}\n{"prompt":"b","eos":null}\n')
            q=requests([],p,8,3,100)
            self.assertEqual(q,[('a',1,3),('b',8,None)])
            with self.assertRaises(ValueError):
                requests(['a'],p,8,3,100)
            for row in ['{}','{"prompt":"x","eos":100}','{"prompt":"x","tokens":true}',
                        '{"prompt":"x","token":1}','{"prompt":"x","tokens":65}',
                        '{"prompt":"x","eos":-1}','{"prompt":"a"}\n'*32,'']:
                with self.subTest(row=row):
                    p.write_text(row)
                    with self.assertRaises(ValueError):
                        requests([],p,8,3,100)

    def test_limits(self):
        tok=SimpleNamespace(encode=lambda text,**kwargs: SimpleNamespace(ids=[5]*len(text)))
        queue=requests(['a'*449],None,64,None,100)
        self.assertTrue(frames(queue,tok,100,False)[0].startswith('449 64 4294967295 '))
        for text in ('','x'*450):
            with self.assertRaises(ValueError):
                frames([(text,64,None)],tok,100,False)
        with self.assertRaises(ValueError):
            frames(queue,tok,100,True)
        self.assertEqual(len(frames(queue*4,tok,100,True)),4)

    def test_profile_and_legacy(self):
        for profile in (False,True):
            with tempfile.TemporaryDirectory(dir='/tmp') as d, socket.socket(socket.AF_UNIX) as server:
                path=Path(d)/'uart'
                server.bind(str(path))
                server.listen()
                server.settimeout(3)
                def serve():
                    port,_=server.accept()
                    with port,port.makefile('rb') as f:
                        port.settimeout(3)
                        port.sendall(b'AIOS READY\n')
                        if f.readline()==b'1 1 4294967295 2\n':
                            port.sendall(b'AIOS INFER\nAIOS IDS 3\nAIOS ROWCHECK 4\nAIOS READY\n')
                        if f.readline()==b'0\n':
                            port.sendall(b'\nAIOS DONE\n')
                t=threading.Thread(target=serve)
                t.start()
                out=io.StringIO()
                with contextlib.redirect_stdout(out):
                    exchange(path,[b'1 1 4294967295 2'],profile_start=0 if profile else None)
                t.join(timeout=4)
                self.assertFalse(t.is_alive())
                self.assertEqual('BOOT_US' in out.getvalue(),profile)
                self.assertEqual('OVERHEAD_US' in out.getvalue(),profile)
                self.assertIn('AIOS ROWCHECK 4\n',out.getvalue())

    def test_parser(self):
        source=('BOOT_US 90\nAIOS INFER\nINFER_US 42\nAIOS IDS 1 2 3 4 5\nAIOS ROWCHECK 4\n'
                'AIOS VERIFY 0 0 0 1 3\nOVERHEAD_US 3 1\nAIOS DONE\nSESSION_US 150\n')
        def read(t):
            return parse(t,['one'],{'one':'1 5 4294967295 2'},True)
        self.assertEqual(read(source)['service'],46)
        for bad in (source.replace('1 3\n','1 1\n'),source.replace('150','110'),
                    source.replace('1 2 3 4 5','1 2 3'),source+'extra\n'):
            with self.assertRaises(ValueError):
                read(bad)

    def test_controller_guards(self):
        import sys
        for state in ('status: running','status: stopped'):
            config=('name: aios-baremetal\nboot: order=virtio4\nserial0: socket\ncores: 4\n'
                    'kvm: 1\nmemory: 3072\ncpu: host\nmachine: q35\n'
                    'virtio11: local-lvm:vm-107-disk-12,backup=0,ro=0,size=1202M')
            calls=[]
            def mock(cmd,**kwargs):
                calls.append(cmd[1])
                return config if cmd[1]=='config' else state
            inputs=json.dumps([['1 1 4294967295 1'],False,False,True,True])
            with patch('subprocess.check_output',mock),patch('sys.stdin',io.StringIO(inputs)),patch('sys.argv',['test','107']):
                with self.assertRaises(RuntimeError):
                    exec(CONTROLLER,{'sys':sys})
            self.assertEqual(calls,['config','status'])

    def test_group(self):
        reply='AIOS INFER\nINFER_US 2\nAIOS IDS 3 4 5 6 7\n'
        for i,n in enumerate([1,1,2,1]):
            reply+=f'AIOS LANE {i} {n} 0\nAIOS ROWCHECK 4\n'
        self.assertEqual(unpack_groups(reply+'AIOS DONE\n',4),[[3],[4],[5,6],[7]])


if __name__=='__main__':
    unittest.main()
