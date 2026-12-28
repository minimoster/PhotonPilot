"""Include the repository contracts when building a standalone worker wheel."""
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildContracts(build_py):
    def run(self):
        super().run()
        source = Path(__file__).resolve().parents[2] / "packages/contracts"
        target = Path(self.build_lib) / "photonpilot_worker/contracts"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("pdk-guardrails.v1.json", "experiment.v2.schema.json", "pdk-guardrails.v1.schema.json"):
            self.copy_file(str(source / name), str(target / name))


setup(cmdclass={"build_py": BuildContracts})
