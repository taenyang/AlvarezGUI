import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.provision_android_world_emulator import render_unit, slot_specs, ssh_run, wait_health


class EmulatorProvisionTest(unittest.TestCase):
    def test_slot_specs_and_unit_are_deterministic(self) -> None:
        self.assertEqual(
            slot_specs(3, 5000, "androidworld-official"),
            [
                ("androidworld-official", "http://127.0.0.1:5000", 5000),
                ("androidworld-official-2", "http://127.0.0.1:5001", 5001),
                ("androidworld-official-3", "http://127.0.0.1:5002", 5002),
            ],
        )
        unit = render_unit(Path("/home/github/AlvarezGUI-emulator"))
        self.assertIn("Environment=PYTHONPATH=/home/github/AlvarezGUI-emulator/src", unit)
        self.assertIn("EnvironmentFile=/home/github/AlvarezGUI-emulator/var/emulator.env", unit)
        self.assertIn("WantedBy=multi-user.target", unit)
    def test_health_wait_retries_connection_reset_during_boot(self) -> None:
        class Healthy:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None

        with patch(
            "scripts.provision_android_world_emulator.urllib.request.urlopen",
            side_effect=[ConnectionResetError("booting"), Healthy()],
        ), patch("scripts.provision_android_world_emulator.time.sleep"):
            wait_health("container", "http://127.0.0.1:5000", timeout=1)

    def test_remote_inspect_can_report_a_missing_image(self) -> None:
        with patch("scripts.provision_android_world_emulator.run") as mocked:
            ssh_run("root@host", "key", "docker image inspect missing", check=False)
        mocked.assert_called_once_with(
            ["ssh", "-i", "key", "-o", "BatchMode=yes", "root@host", "docker image inspect missing"],
            capture=False,
            check=False,
        )


if __name__ == "__main__":
    unittest.main()
