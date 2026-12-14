"""Файлы развёртывания, поведение которых видно только под systemd.

Шаблон юнита без секции ``[Install]`` принимается systemd, запускается вручную,
но ``systemctl enable`` для его экземпляра ничего не делает: юнит остаётся
``static``, автозапуск после перезагрузки не включается.

``PrivateDevices=yes`` и ``ProtectClock=yes`` шаблона включают в cgroup сервиса
фильтр узлов устройств: узел GPU виден в ``/dev``, но ``open()`` для него даёт
``EPERM``, и драйвер CUDA не инициализируется (torch: ``Found no NVIDIA
driver``). Отключение только одной из опций фильтр не снимает.
"""

from __future__ import annotations

import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIT_TEMPLATE = PROJECT_ROOT / "deploy" / "systemd" / "phonoscopic-qa@.service"
GPU_DROP_IN = PROJECT_ROOT / "deploy" / "systemd" / "gpu.conf"
DEVICE_FILTERS = ("PrivateDevices", "ProtectClock")


def unit_sections(path: Path) -> dict[str, list[str]]:
    """Секции юнита → строки без комментариев и пустых."""
    sections: dict[str, list[str]] = {}
    current = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            current = line
            sections[current] = []
        elif line and not line.startswith("#") and current:
            sections[current].append(line)
    return sections


class UnitTemplateTests(unittest.TestCase):
    def test_instance_can_be_enabled_for_boot(self) -> None:
        sections = unit_sections(UNIT_TEMPLATE)
        self.assertIn("[Install]", sections, "без [Install] systemctl enable оставляет экземпляр static")
        self.assertEqual(sections["[Install]"], ["WantedBy=multi-user.target"])


def service_settings(path: Path) -> dict[str, str]:
    """Опции ``[Service]`` файла юнита → значения."""
    return dict(line.split("=", 1) for line in unit_sections(path)["[Service]"])


class GpuDropInTests(unittest.TestCase):
    def test_drop_in_lifts_every_device_filter_of_the_template(self) -> None:
        template = service_settings(UNIT_TEMPLATE)
        drop_in = service_settings(GPU_DROP_IN)
        for option in DEVICE_FILTERS:
            self.assertEqual(template[option], "yes", f"{option} больше не включается шаблоном — тест устарел")
            self.assertEqual(drop_in.get(option), "no", f"{option}=yes шаблона остаётся в силе: драйвер CUDA не откроет устройство GPU")


if __name__ == "__main__":
    unittest.main()
