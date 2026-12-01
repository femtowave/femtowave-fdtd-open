#!/usr/bin/env python3
"""Host regression checks for the resonance gates, including no-peak spectra."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import step3
import step3_review


class ResonanceGates(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.freq=np.linspace(299.792458,749.481145,1201)
        self.lam=299792.458/self.freq

    def case(self,name,peak=760,height=.8,band_edge=False):
        folder=self.root/name; folder.mkdir()
        a=np.linspace(.1,.2,1201) if peak is None else height*np.exp(-((self.lam-peak)/25)**2)
        if band_edge: a+=.98*np.exp(-((self.lam-400)/20)**2)
        np.savetxt(folder/'spectra.dat',np.column_stack((self.freq,1-a,np.zeros(1201),a)))
        (folder/'exit.txt').write_text('0')
        (folder/'log.txt').write_text('[SHUTOFF] stopped at step 100')
        (folder/'job.txt').write_text('synthetic')
        (folder/'gpu.txt').write_text('synthetic')
        return folder

    def test_geometry_continuity_and_units(self):
        for t in (10,15,20,30):
            for r in (60,75,90,105):
                g=step3.geometry(t,r); o={v['name']:v for v in g['objects']}
                self.assertEqual(g['units'],'nm')
                self.assertEqual(o['spacer']['center'][2]+o['spacer']['size'][2]/2,0)
                self.assertEqual(o['disk']['center'][2]+o['disk']['height']/2,-t)
                self.assertEqual(o['disk']['radius'],r)

    def test_excludes_larger_band_edge(self):
        m=step3.measure(self.case('edge',band_edge=True))
        self.assertLess(abs(m['peak_nm']-760),1)

    def test_incomplete_and_absent_peak_are_rejected(self):
        f=self.case('incomplete')
        np.savetxt(f/'spectra.dat',np.loadtxt(f/'spectra.dat')[:-1])
        with self.assertRaises(ValueError): step3.measure(f)
        with self.assertRaisesRegex(ValueError,'no interior resonance'):
            step3.measure(self.case('no_peak',peak=None))

    def test_review_keeps_original_void_and_excludes_outside_window(self):
        for i,(t,r) in enumerate(( (t,r) for t in (10,15,20,30) for r in (60,75,90,105))):
            self.case(f'sw_t{t}_r{r}',peak=None if i==0 else 950 if i==1 else 750,
                      height=.99 if i==1 else .8 if i==5 else .5)
        output=io.StringIO()
        with patch.object(step3_review,'HERE',self.root), contextlib.redirect_stdout(output):
            rows,chosen=step3_review.review(self.root)
        self.assertIsNone(rows[0]['peak_nm'])
        self.assertTrue(rows[0]['shutoff'])
        self.assertEqual((chosen['spacer_nm'],chosen['radius_nm']),(15,75))
        self.assertIn('[VOID] SW_selection',output.getvalue())

    def test_finest_red_and_missing_void(self):
        for dx,peak in [('10',790),('5',770),('2.5',760),('1.25',750)]:
            self.case('cv_dx'+dx,peak=peak)
        output=io.StringIO()
        with patch.object(step3,'HERE',self.root), contextlib.redirect_stdout(output):
            step3.convergence(self.root)
        self.assertIn('[FAIL] CV_mesh',output.getvalue())
        (self.root/'cv_dx1.25/exit.txt').unlink()
        output=io.StringIO()
        with patch.object(step3,'HERE',self.root), contextlib.redirect_stdout(output):
            step3.convergence(self.root)
        self.assertIn('[VOID] CV_mesh',output.getvalue())


if __name__=='__main__': unittest.main()
