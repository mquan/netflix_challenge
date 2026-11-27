"""Numeric solve and held-out-label isolation for local GP inference."""
import array
import pathlib
import struct
import subprocess
import tempfile
import unittest
from test_joint import dataset, run

GP = str(pathlib.Path('build/moonshot_gp').resolve())


class LocalGPTests(unittest.TestCase):
    def test_analytic_posterior(self):
        subprocess.run([GP, '--self-test'], check=True)

    def test_probe_label_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = pathlib.Path(temp)
            for name in ('a', 'b'):
                dataset(p/(name+'.bin'), change_fold=0 if name == 'b' else None)
                run('joint', '--data', p/(name+'.bin'), '--model', p/(name+'.model'),
                    '--iterations', 1, '--factors', 4)
                subprocess.run([GP, '--data', str(p/(name+'.bin')),
                                '--model', str(p/(name+'.model')),
                                '--output', str(p/name), '--neighbors', '2',
                                '--time-scale', '30', '--persistent', '.5', '--implicit-mix', '.5'], check=True, capture_output=True)
            for suffix in ('.0.f32', '.1.f32', '.2.f32', '.3.f32', '.base.f32',
                           '.support.f32', '.strongest.f32', '.effective-neighbors.f32'):
                self.assertEqual((p/('a'+suffix)).read_bytes(), (p/('b'+suffix)).read_bytes())
            mask = array.array('f', (p/'a.mask.f32').read_bytes())
            self.assertEqual(list(mask), [1.0]*200)


    def test_appended_unlabeled_query(self):
        with tempfile.TemporaryDirectory() as temp:
            p = pathlib.Path(temp)
            rows = dataset(p/'data')
            run('joint', '--data', p/'data', '--model', p/'model', '--iterations', 1, '--factors', 4)
            args = [GP, '--data', str(p/'data'), '--model', str(p/'model'), '--neighbors', '2']
            subprocess.run(args+['--output', str(p/'before')], check=True, capture_output=True)
            user, item, day, _ = rows[1]
            (p/'query').write_bytes(struct.pack('<IHHB3x',user,item,day,0))
            run_with_extra = subprocess.run(args+['--append-unlabeled-queries',str(p/'query'),
                '--output',str(p/'after')], check=True, capture_output=True, text=True)
            self.assertIn('count=200',run_with_extra.stdout)
            for suffix in ('.0.f32','.1.f32','.2.f32','.3.f32','.base.f32'):
                before = (p/('before'+suffix)).read_bytes()
                self.assertEqual((p/('after'+suffix)).read_bytes(),before+before[4:8])


if __name__ == '__main__':
    unittest.main()
