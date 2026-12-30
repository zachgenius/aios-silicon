import unittest
from copy import deepcopy
from hardware import load,select,validate,HERE

class Profiles(unittest.TestCase):
    def test_selection(self):
        for name,expected in [('arm64','neon'),('q35','sse2'),('q35-wide','avx2'),('simulation','sse2')]:
            p=load(HERE/'targets'/f'{name}.toml')
            self.assertEqual(select(p),expected)
            with self.assertRaises(ValueError):
                select(p,p['memory_mib']<<20)
        p=load(HERE/'targets/q35-wide.toml')
        p['features'].remove('f16c')
        self.assertEqual(select(validate(p)),'sse2')
        p['features'].remove('avx')
        with self.assertRaises(ValueError):
            validate(p)

    def test_zmm(self):
        p=load(HERE/"targets/q35-zmm.toml")
        self.assertEqual(select(p),"avx512f")
        self.assertEqual(select(load(HERE/'targets/linux-zmm.toml')),"avx512f")
        for missing in ("avx2","avx","f16c","fma","sse2"):
            with self.assertRaises(ValueError):
                validate(dict(p,features=[f for f in p["features"] if f!=missing]))

    def test_projection_auto(self):
        from hardware import projection_schedule
        base=load(HERE/"targets/q35-zmm.toml")
        tuned=validate(dict(base,microarchitecture="zen5"))
        self.assertEqual(projection_schedule(tuned,"auto"),"zen5")
        self.assertEqual(projection_schedule(base,"auto"),"register")
        self.assertEqual(projection_schedule(tuned,"standard"),"standard")
        self.assertEqual(projection_schedule(tuned,"register"),"register")
        for profile in (None,load(HERE/"targets/q35-wide.toml"),load(HERE/"targets/arm64.toml")):
            self.assertEqual(projection_schedule(profile,"auto"),"standard")
        for profile in (dict(base,microarchitecture="unknown"),dict(base,microarchitecture=True),
                        dict(load(HERE/"targets/q35-wide.toml"),microarchitecture="zen5")):
            with self.assertRaises(ValueError):
                validate(profile)

    def test_feedback_profile(self):
        p=load(HERE/"targets/linux-zmm.toml")
        opts=dict(attention_peak="avx512",attention_rows=4,prefill="avx512",feedback="heads")
        validate(dict(p,kernels=opts))
        for bad in (dict(opts,feedback=False),dict(opts,feedback="parallel"),
                    dict(opts,prefill="avx512-asm"),dict(feedback="heads")):
            with self.assertRaisesRegex(ValueError,"feedback"):
                validate(dict(p,kernels=bad))

    def test_kv_tile(self):
        p=load(HERE/"targets/linux-zmm.toml")
        opts=dict(attention_peak="avx512",attention_rows=4,prefill="avx512",feedback="heads")
        validate(dict(p,kernels=dict(opts,kv_tile=64)))
        validate(dict(p,kernels=dict(opts,kv_tile="auto")))
        for size in (False,32,0,64.,128,"64","automatic"):
            with self.assertRaisesRegex(ValueError,"kv_tile"):
                validate(dict(p,kernels=dict(opts,kv_tile=size)))
        del opts["feedback"]
        with self.assertRaisesRegex(ValueError,"kv_tile"):
            validate(dict(p,kernels=dict(opts,kv_tile=64)))

    def test_peak_binding(self):
        from hardware import attention_peak
        p=load(HERE/"targets/linux-zmm.toml")
        self.assertEqual(attention_peak(p,"shared"),"scalar")
        for mode in ("avx512","avx512-asm"):
            kernels=dict(attention_peak=mode)
            target=validate(dict(p,kernels=kernels))
            self.assertEqual(attention_peak(target,"shared"),mode)
            with self.assertRaises(ValueError):
                attention_peak(target,"fused")
            for name in ("q35-wide","arm64"):
                with self.assertRaises(ValueError):
                    validate(dict(load(HERE/"targets"/(name+".toml")),kernels=kernels))
        for bad in ([],dict(peak="avx512"),dict(attention_peak="unknown")):
            with self.assertRaises(ValueError):
                validate(dict(p,kernels=bad))

    def test_row_binding(self):
        from hardware import attention_kernel
        base=load(HERE/"targets/linux-zmm.toml")
        kernels=dict(attention_peak="avx512",attention_rows=4)
        target=validate(dict(base,kernels=kernels))
        self.assertEqual(attention_kernel(target,"shared"),"avx512-rows")
        with self.assertRaises(ValueError):
            attention_kernel(target,"fused")
        for bad in [dict(attention_rows=4),dict(kernels,attention_peak="avx512-asm"),
                    *(dict(kernels,attention_rows=v) for v in (2,4.0,True,"4",8))]:
            with self.assertRaises(ValueError):
                validate(dict(base,kernels=bad))

    def test_prefill_binding(self):
        from hardware import attention_kernel
        base=load(HERE/"targets/linux-zmm.toml")
        rows=dict(attention_peak="avx512",attention_rows=4)
        for mode,suffix in (("avx512",""),("avx512-asm","-asm")):
            target=validate(dict(base,kernels=dict(rows,prefill=mode)))
            self.assertEqual(attention_kernel(target,"shared","register"),"avx512-prefill"+suffix)
            for args in (("shared","standard"),("fused","register")):
                with self.assertRaises(ValueError):
                    attention_kernel(target,*args)
        for kernels in (dict(prefill="avx512"),dict(rows,prefill=True),dict(rows,prefill="other")):
            with self.assertRaises(ValueError):
                validate(dict(base,kernels=kernels))

    def test_large_contiguous_guest(self):
        arena=2292957184
        with self.assertRaisesRegex(ValueError,"q35-large"):
            select(load(HERE/"targets/q35-wide.toml"),arena)
        self.assertEqual(select(load(HERE/"targets/q35-large.toml"),arena),"avx2")
        with self.assertRaisesRegex(ValueError,"q35-large"):
            select(load(HERE/"targets/q35-zmm.toml"),arena)
        self.assertEqual(select(load(HERE/"targets/q35-large-zmm.toml"),arena),"avx512f")

    def test_large_high_memory(self):
        large = load(HERE/"targets/q35-large-zmm.toml")
        bigger = load(HERE/"targets/q35-8g-zmm.toml")
        linux = load(HERE/"targets/linux-8g-zmm.toml")
        for profile, gib in ((large,4),(bigger,6)):
            self.assertEqual(select(profile,gib<<30),"avx512f")
            with self.assertRaisesRegex(ValueError,"contiguous q35"):
                select(profile,(gib<<30)+1)
        self.assertEqual(select(linux,5157765120),"avx512f")
        self.assertEqual(select(bigger,5157765120),"avx512f")
        with self.assertRaisesRegex(ValueError,"contiguous q35"):
            select(large,5157765120)

    def test_pci_inventory(self):
        p=load(HERE/'targets/q35.toml')
        g=dict(id='display0',access='unavailable',pci_vendor=4660,pci_device=4369)
        p['gpu']=[g]
        self.assertEqual(select(validate(p)),'sse2')
        for update in [dict(width=32),dict(pci_device=-1),dict(access='metal')]:
            with self.assertRaises(ValueError):
                validate(dict(p,gpu=[dict(g,**update)]))

    def test_no_implicit_driver(self):
        base=load(HERE/'targets/simulation.toml')
        for invalid in [dict(width=17),dict(access='metal'),dict(access='cuda'),
                        dict(id='amd-test'),dict(memory='unified'),dict(capacity_mib=-1)]:
            p=deepcopy(base)
            p['gpu'][0].update(invalid)
            with self.assertRaises(ValueError):
                validate(p)
        for invalid in [dict(features=['sse2','unk']),dict(architecture='riscv'),dict(memory_mib=True),
                        dict(gpu={}),dict(typo='avx2')]:
            with self.assertRaises(ValueError):
                validate(dict(base,**invalid))

if __name__=='__main__':
    unittest.main()
