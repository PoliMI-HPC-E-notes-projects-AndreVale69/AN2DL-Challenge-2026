"""Offline tests for the accelerator selection logic (no GPU or downloads needed)."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("prepare_env", Path(__file__).resolve().parents[1] / "prepare-env.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class CudaSelectionTests(unittest.TestCase):
    def select(self, cuda, capabilities):
        banner = f"CUDA Version: {cuda}"
        rows = "\n".join(f"GPU {i}, {cc}, 590.00" for i, cc in enumerate(capabilities))
        return prepare.choose_cuda(banner, rows)[0]

    def test_pascal_requires_legacy_wheel(self):
        self.assertEqual(self.select("13.2", ["6.1"]), "cu126")
        self.assertIsNone(self.select("12.4", ["6.1"]))

    def test_blackwell_requires_modern_wheel(self):
        self.assertEqual(self.select("13.2", ["12.0"]), "cu132")
        self.assertEqual(self.select("13.0", ["12.0"]), "cu130")
        self.assertIsNone(self.select("12.8", ["12.0"]))

    def test_turing_chooses_highest_supported_build(self):
        for cuda, expected in [("13.4", "cu132"), ("13.0", "cu130"), ("12.8", "cu126")]:
            with self.subTest(cuda=cuda):
                self.assertEqual(self.select(cuda, ["7.5"]), expected)

    def test_mixed_architectures(self):
        self.assertEqual(self.select("13.2", ["6.1", "8.6"]), "cu126")
        self.assertIsNone(self.select("13.2", ["6.1", "12.0"]))

    def test_unknown_or_missing_metadata(self):
        self.assertIsNone(self.select("13.2", ["N/A"]))
        self.assertIsNone(self.select("13.2", ["14.0"]))
        self.assertIsNone(self.select("13.2", []))
        self.assertIsNone(prepare.choose_cuda("", "GPU, 8.6, 590.00")[0])


class DetectionTests(unittest.TestCase):
    def test_intel_and_cpu(self):
        with patch.object(prepare.platform, "system", return_value="Linux"), patch.object(prepare, "gpu_platform", return_value=True), patch.object(prepare, "nvidia_executable", return_value=None):
            with patch.object(prepare, "intel_gpu", return_value="Intel Arc"):
                self.assertEqual(prepare.detect()[0], "xpu")
            with patch.object(prepare, "intel_gpu", return_value=""):
                self.assertEqual(prepare.detect()[0], "cpu")

    def test_hidden_gpu_in_container(self):
        # sysfs/PCI discovery alone is insufficient when /dev/dri is absent.
        with patch.object(prepare.platform, "system", return_value="Linux"), patch.object(prepare.Path, "glob", return_value=[]):
            self.assertEqual(prepare.intel_gpu(), "")

    def test_apple_silicon(self):
        with patch.object(prepare.platform, "system", return_value="Darwin"):
            self.assertEqual(prepare.detect()[0], "cpu")

    def test_nvidia_preferred(self):
        with patch.object(prepare.platform, "system", return_value="Linux"), patch.object(prepare, "gpu_platform", return_value=True), patch.object(prepare, "nvidia_executable", return_value="nvidia-smi"), patch.object(prepare, "capture", side_effect=["CUDA Version: 13.2", "RTX 5090, 12.0, 590.00"]):
            self.assertEqual(prepare.detect()[0], "cu132")

    def test_sync_flags(self):
        with patch.object(prepare, "uv") as uv:
            prepare.sync("xpu")
            uv.assert_called_once_with("sync", "--locked", "--python", "3.12", "--no-group", "cpu-default", "--extra", "xpu")


class PromptTests(unittest.TestCase):
    def test_numbered_choices_and_safe_default(self):
        for response, expected in [("1", True), ("2", False), ("", False), ("yes", True), ("no", False)]:
            with self.subTest(response=response), patch("builtins.input", return_value=response), patch("builtins.print"):
                self.assertEqual(prepare.confirmed("Install?", False), expected)

    def test_invalid_choice_reprompts(self):
        with patch("builtins.input", side_effect=["invalid", "1"]) as prompt, patch("builtins.print"):
            self.assertTrue(prepare.confirmed("Install?", False))
            self.assertEqual(prompt.call_count, 2)

    def test_unattended_mode_and_eof(self):
        with patch("builtins.input", side_effect=AssertionError("Unexpected prompt")), patch("builtins.print"):
            self.assertTrue(prepare.confirmed("Install?", True))
        with patch("builtins.input", side_effect=EOFError), patch("builtins.print"):
            self.assertFalse(prepare.confirmed("Install?", False))

    def test_no_color_when_redirected_or_disabled(self):
        with patch.object(prepare.sys.stdout, "isatty", return_value=False):
            self.assertEqual(prepare.styled("OK", "32"), "OK")
        with patch.object(prepare.sys.stdout, "isatty", return_value=True), patch.dict(prepare.os.environ, {"NO_COLOR": ""}):
            self.assertEqual(prepare.styled("OK", "32"), "OK")


if __name__ == "__main__":
    unittest.main()
