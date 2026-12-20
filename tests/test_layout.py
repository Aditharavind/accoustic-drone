"""Independent coordinate-frame checks for revised field geometry."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest, sys
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import array_layout as layout
from sound_direction import array_geometry

class LayoutTest(unittest.TestCase):
    def test_yaw_and_translation(self):
        original,_=array_geometry()
        changed=layout.factory()
        for p in changed.values():
            p['yaw_deg']+=90
            p['x_m']+=6
            p['height_m']+=1
        moved,_=array_geometry(32.,changed)
        for name,q in original.items():
            expected=np.column_stack([-q[:,1],q[:,0],q[:,2]])
            np.testing.assert_allclose(moved[name],expected,atol=1e-6)

    def test_tilt_and_roll(self):
        xyz,_=array_geometry()
        changed=layout.factory()
        changed['A8'].update(tilt_deg=30,roll_deg=90)
        rotated,_=array_geometry(32.,changed)
        # The original right axis now points downward along the tilted plate.
        x=xyz['A8']
        expected=np.column_stack([.5*x[:,1],x[:,2],-np.sqrt(.75)*x[:,1]])
        np.testing.assert_allclose(rotated['A8'],expected,atol=1e-6)

    def test_roundtrip(self):
        with TemporaryDirectory() as root, patch.object(layout,'SAVED',Path(root)/'layout.json'):
            d=layout.load()
            d['C9']['yaw_deg']=-25
            layout.save(d)
            self.assertEqual(layout.load()['C9']['yaw_deg'],335)
            d['B2']['height_m']=float('nan')
            with self.assertRaises(ValueError):layout.save(d)
            self.assertEqual(layout.load()['C9']['yaw_deg'],335)

if __name__=='__main__':unittest.main()

class TestAdvisory(unittest.TestCase):
    def test_wrap_and_missing(self):
        from acoustics import Review
        review=Review()
        def step(az,el=2):
            row=dict(azimuth_deg=az,elevation_deg=el,spatial_valid=az is not None,
                     state='OK',drone_present=True,dsp_status='CUSTOM_LAYOUT')
            review.update(row)
            self.assertTrue(row['drone_present'])
            return row['steady_low_bearing']
        for a in (359,2,1,None,358,357,0):
            self.assertFalse(step(a))
        self.assertTrue(step(3))
        self.assertFalse(step(None))
        self.assertFalse(step(1,20))
        self.assertFalse(step(359))
