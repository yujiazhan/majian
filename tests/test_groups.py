import argparse
import unittest

from app.serve import parse_groups


class DeviceGroups(unittest.TestCase):
    def test_layouts(self):
        for name, replicas, ranks in (("8x-tp1", 8, 1), ("4x-tp2", 4, 2),
                                      ("2x-tp4", 2, 4), ("1x-tp8", 1, 8)):
            groups = parse_groups(name)
            self.assertEqual(len(groups), replicas)
            self.assertTrue(all(len(group.split(",")) == ranks for group in groups))
            self.assertEqual(",".join(groups), "0,1,2,3,4,5,6,7")
        self.assertEqual(parse_groups("4,6/1,2"), ["4,6", "1,2"])
        for bad in ("0,1/01", "3/", "9x-tp1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_groups(bad)
