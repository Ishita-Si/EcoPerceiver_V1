from setuptools import setup, find_packages

setup(
    name='ecoperceiver-moe',
    version='0.1.0',
    author='Ishita Singh',
    description='EcoPerceiverMoE: Sparse MoE + Physics-Informed Loss for Carbon Flux Prediction',
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'torchvision>=0.15.0',
        'einops>=0.7.0',
        'numpy>=1.24.0',
        'pandas>=2.0.0',
        'tqdm>=4.65.0',
        'Pillow>=10.0.0',
    ],
    python_requires='>=3.9',
)
