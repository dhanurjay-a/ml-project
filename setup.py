from setuptools import setup,find_packages
from typing import List

def get_requirements(path:str) ->List[str]:
    requirements = []
    with open(path,'r') as file:
        requirements = file.readlines()

    requirements = [re.replace('\n','') for re in requirements]

    if '-e .' in requirements:
        requirements.remove('-e .')
    return requirements

setup(
    name='mlproject',
    version='0.0.1',
    author='dhanurjaya malik',
    author_email='dhanurjayamalik6@gmail.com',
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=get_requirements('requirements.txt')
)