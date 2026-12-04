###################################################################################
#   Copyright (c) 2026 STMicroelectronics.
#   All rights reserved.
#   This software is licensed under terms that can be found in the LICENSE file in
#   the root directory of this software component.
#   If no LICENSE file comes with this software, it is provided AS-IS.
###################################################################################


import os
import glob
import pathlib
from setuptools import setup, find_packages

PURE_WHEEL = os.environ.get("NEUTRINO_PURE_WHEEL", "1") == "1"

if PURE_WHEEL:
    setup(
        packages=find_packages(
            where=".",
            include=["neutrino*"],
            exclude=["tests*", "examples*", "docs*", "build*"],
        ),
    )
else:
    try:
        from setuptools import Extension
        from setuptools.command.build_ext import build_ext as _build_ext
        from Cython.Build import cythonize

        base = pathlib.Path(__file__).parent.resolve()

        extensions = [
            Extension(
                name=str(p.relative_to(base)).replace("/", ".").replace(".py", ""),
                sources=[str(p)],
            )
            for p in base.glob("neutrino/**/*.py")
            if "__init__" not in p.name
        ]

        class build_ext(_build_ext):
            def run(self):
                super().run()
                # Remove .py from build/lib
                for pyfile in glob.glob(
                    os.path.join(self.build_lib, "neutrino/**/*.py"),
                    recursive=True
                ):
                    if "__init__" not in os.path.basename(pyfile):
                        print(f"Removing from build_lib: {pyfile}")
                        os.remove(pyfile)

                # Remove .py from source tree where .so exists
                for pyfile in glob.glob(
                    os.path.join(str(base), "neutrino/**/*.py"),
                    recursive=True
                ):
                    if "__init__" not in os.path.basename(pyfile):
                        so_counterpart = pyfile.replace(".py", ".cpython-*.so")
                        if glob.glob(so_counterpart):
                            print(f"Removing inplace source: {pyfile}")
                            os.remove(pyfile)

        setup(
            packages=find_packages(
                where=".",
                include=["neutrino*"],
                exclude=["tests*", "examples*", "docs*", "build*"],
            ),
            ext_modules=cythonize(
                extensions,
                compiler_directives={"language_level": "3"},
                annotate=False,
                build_dir="build/cython",
            ),
            cmdclass={"build_ext": build_ext},
        )

    except ImportError:
        print("Cython not available, falling back to pure Python")
        setup(
            packages=find_packages(
                where=".",
                include=["neutrino*"],
                exclude=["tests*", "examples*", "docs*", "build*"],
            ),
        )