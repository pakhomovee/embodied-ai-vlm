
## Description 
This branch contains some experiments for training an agent for the Craftax-Classic environment, a 2D simplified version of minecraft. The challenges are long term planning for task like crafting items and survival. 

## Structure
- different experiments should be isolated in different folders at the top level, each set up with its own uv environment 
- each folder should contain a [FOLDDERNAME].md with a very brief description of the experiment and results
- for cloned repos, include an INSTALLATION.md which provides findings during the installation, to enable fast setup next time 
- for scripts that are meant for human use, dont accept cli arguments. hardcode parameters in the script
- for jobs ran on hpc refer to hpc-cluster-docs/HPC.md
- commands in .md files must be runnable from the repository root; prefix local script paths with their experiment directory and set the working directory when the script expects paths relative to its own folder
- when working in the terminal, give the path of the output files (eg `~/Projects/...`)
