from setuptools import setup, find_packages

setup(
    name="panjika",
    version="2.0.0",
    description="Panjika: Universal Sub-Pixel Lunar Co-Registration Engine for Chandrayaan-2 Planetary Imagery (ISRO Problem 26166)",
    author="Praneet Singh",
    packages=find_packages(include=["app", "app.*", "core", "core.*", "data", "data.*", "models", "models.*", "pipeline", "pipeline.*", "tools", "tools.*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.22.0",
        "scipy>=1.9.0",
        "opencv-python>=4.7.0",
        "scikit-image>=0.20.0",
        "pandas>=1.5.0",
        "shapely>=2.0.0",
        "matplotlib>=3.6.0",
        "streamlit>=1.20.0",
        "tqdm>=4.65.0",
    ],
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Astronomy",
        "Topic :: Scientific/Engineering :: Image Processing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
