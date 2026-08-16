import unittest

from kalshiwx.patch_pipeline import parse_patch_field


class PatchFieldTests(unittest.TestCase):
    def test_parse_exact_selector_and_packing(self):
        field = parse_patch_field("temperature=2t,heightAboveGround,2,0.01,273.15")
        self.assertEqual(field.name, "temperature")
        self.assertEqual(field.selector.short_name, "2t")
        self.assertEqual(field.selector.type_of_level, "heightAboveGround")
        self.assertEqual(field.selector.level, 2)
        self.assertEqual(field.scale, 0.01)
        self.assertEqual(field.offset, 273.15)

    def test_parse_wildcard_level(self):
        field = parse_patch_field("cloud=tcc,*,*,0.01,0")
        self.assertIsNone(field.selector.type_of_level)
        self.assertIsNone(field.selector.level)

    def test_bad_definition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "NAME=SHORT"):
            parse_patch_field("temperature=2t")


if __name__ == "__main__":
    unittest.main()

