"""No VM required. Exercise the exact controller sent over SSH."""
import io,json,sys,unittest
from pathlib import Path
from unittest.mock import patch
from ask import CONTROLLER


class FirmwareTests(unittest.TestCase):
    def setUp(self):
        self.config={'name':'aios-baremetal','bios':'ovmf','boot':'order=virtio4','onboot':'0',
                     'cores':'4','sockets':'1','kvm':'1','memory':'3072','machine':'q35',
                     'cpu':'host','serial0':'socket',
                     'virtio12':'local-lvm:vm-107-disk-13,backup=0,ro=1,size=1165224K',
                     'virtio14':'local-lvm:vm-107-disk-15,backup=0,ro=1,size=1028K'}
        self.running=False
        self.actions=[]

    def qm(self,cmd,**kw):
        op=cmd[1]
        self.assertEqual(cmd[2],'107')
        if op=='config':
            return '\n'.join(k+': '+v for k,v in self.config.items())
        if op=='status':
            return 'status: '+('running' if self.running else 'stopped')
        self.actions.append(op)
        if op=='set':
            self.assertFalse(self.running)
            for k,v in zip(cmd[3::2],cmd[4::2],strict=True):
                self.assertIn(k,('--boot','--bios'))
                self.config[k[2:]]=v
        else:
            self.assertIn(op,('start','stop'))
            self.running=op=='start'
        return ''

    def execute(self,reader=True):
        data=json.dumps([['2 1 4294967295 1 2'],False,False,False,False,False,True,reader])
        def transport(*a,**kw):
            self.assertTrue(self.running)
            self.assertEqual(self.config['bios'],'seabios')
            self.assertEqual(self.config['boot'],'order=virtio14' if reader else 'order=virtio12')
            raise TimeoutError('guest failure')
        with patch('subprocess.check_output',self.qm),patch('sys.stdin',io.StringIO(data)),patch('sys.argv',['test','107']):
            exec(CONTROLLER,dict(sys=sys,Path=Path,exchange=transport))

    def test_restore_both(self):
        for mode in (True,False):
            original=self.config.copy()
            with self.assertRaisesRegex(TimeoutError,'guest failure'):
                self.execute(mode)
            self.assertEqual(self.config,original)
            self.assertFalse(self.running)
            self.assertEqual(self.actions,['set','start','stop','set'])
            self.actions.clear()

    def test_wrong_config(self):
        for key,wrong in [('virtio12','local-lvm:vm-107-disk-13,size=1165224K'),
                          ('virtio14','local-lvm:vm-107-disk-15,ro=1,size=512K'),
                          ('bios','seabios'),('onboot','1'),('net0','virtio'),('hostpci0','00:01')]:
            with self.subTest(key=key),patch.dict(self.config,{key:wrong}):
                with self.assertRaises(RuntimeError):
                    self.execute()
                self.assertFalse(self.actions)


if __name__=='__main__':
    unittest.main()
