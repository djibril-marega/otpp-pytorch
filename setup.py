from setuptools import setup, find_packages

setup(
  name = 'otpp-pytorch',
  packages = find_packages(exclude=[]),
  version = '0.1.0',
  license='MIT',
  description = 'Optimizer by triangulation on parameters projected - Pytorch',
  author = 'Djibril Marega',
  author_email = 'djibril-marega@gmx.com',
  long_description_content_type = 'text/markdown',
  url = 'https://github.com/djibril-marega/otpp-pytorch.git',
  keywords = [
    'artificial intelligence',
    'deep learning',
    'optimizers',
    'machine learning',
    'pytorch'
  ],
  install_requires=[
    'numpy>=1.22',
    'torch>=2.0',
  ],
  classifiers=[
    'Development Status :: 2 - Pre-Alpha',
    'Intended Audience :: Developers',
    'Topic :: Scientific/Engineering :: Artificial Intelligence',
    'License :: OSI Approved :: MIT License',
    'Programming Language :: Python :: 3.11',
  ],
)