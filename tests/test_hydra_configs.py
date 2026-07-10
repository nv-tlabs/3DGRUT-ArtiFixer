# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from pathlib import Path
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class HydraConfigTests(unittest.TestCase):
    @staticmethod
    def compose_config(config_name: str):
        OmegaConf.register_new_resolver(
            "int_list", lambda values: [int(value) for value in values], replace=True
        )
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            return compose(config_name=config_name, overrides=[])

    def test_sparse_colmap_configs_compose_in_global_package(self) -> None:
        expected_strategies = {
            "apps/colmap_3dgut_sparse": "GSStrategy",
            "apps/colmap_3dgut_sparse_lpips": "GSStrategy",
            "apps/colmap_3dgut_sparse_mcmc": "MCMCStrategy",
            "apps/colmap_3dgut_sparse_mcmc_lpips": "MCMCStrategy",
        }

        for config_name, strategy_method in expected_strategies.items():
            with self.subTest(config_name=config_name):
                config = self.compose_config(config_name)

                self.assertNotIn("apps", config)
                self.assertIn("dataset", config)
                self.assertIn("render", config)
                self.assertEqual(config.strategy.method, strategy_method)

    def test_sparse_mcmc_configs_inherit_mcmc_defaults(self) -> None:
        reference = self.compose_config("apps/colmap_3dgut_mcmc")
        expected_sparse = OmegaConf.to_container(reference, resolve=False)
        self.assertIsInstance(expected_sparse, dict)
        expected_sparse.update(
            {
                "novel_path": None,
                "selected_indices_file": None,
                "train_test_split_file": None,
                "image_path_override": None,
                "num_selected_indices": 1000000,
            }
        )
        expected_lpips = deepcopy(expected_sparse)
        expected_lpips["loss"].update(
            {
                "use_lpips_override": True,
                "lambda_lpips_override": 0.1,
                "lambda_ssim_override": 0.2,
                "lambda_l1_override": 0.8,
                "lambda_reconlosses_override": 0.0,
            }
        )
        expected_configs = {
            "apps/colmap_3dgut_sparse_mcmc": expected_sparse,
            "apps/colmap_3dgut_sparse_mcmc_lpips": expected_lpips,
        }

        for config_name, expected in expected_configs.items():
            with self.subTest(config_name=config_name):
                config = self.compose_config(config_name)

                self.assertEqual(
                    OmegaConf.to_container(config, resolve=False),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
