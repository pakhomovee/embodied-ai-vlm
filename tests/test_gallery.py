import unittest

import numpy as np
import sapien

from so101.simulator.objects import BLOCKS, build_block, build_tape


class GalleryGeometryTest(unittest.TestCase):
    def test_course_symbol_pairs_and_round_faces(self):
        printed = sorted((block for block in BLOCKS if block.symbols), key=lambda b: b.symbols)
        self.assertEqual("".join(b.symbols[0] for b in printed), "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.assertEqual("".join(b.symbols[1] for b in printed), "0123456789>=+−01×÷23456789")
        self.assertEqual([b.symbols[0] for b in printed if b.shape == "cylinder"], list("MNQR"))

    def test_block_dimensions_arch_clearance_and_flat_tape(self):
        scene = sapien.Scene()
        for index, block in enumerate(BLOCKS):
            with self.subTest(block=block.name):
                entity = build_block(scene, block, (index, 0))
                rigid = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                bounds = rigid.get_global_aabb_fast()
                np.testing.assert_allclose(bounds[1] - bounds[0],
                                           np.array(block.size_cm) / 100, atol=0.0002)
                if block.shape == "arch":
                    ray = scene.physx_system.raycast
                    self.assertIsNone(ray([index, -0.05, 0.008], [0, 1, 0], 0.1))
                    self.assertIsNotNone(ray([index, -0.05, 0.025], [0, 1, 0], 0.1))

        tape = build_tape(scene)
        body = tape.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
        self.assertEqual(len(body.get_collision_shapes()), 0)
