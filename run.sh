cd /public/home/iscaslpscs2/xinzhe.chen/rocm-dcublas/projects/rocblas
rm -rf build
unset HIP_PATH HIP_DIR HIPBLASLT_DIR CMAKE_PREFIX_PATH
module unload compiler/rocm/dtk/22.10.1 
module load compiler/rocm/dtk/25.04.3
export ROCM_PATH=/public/software/compiler/dtk/dtk-25.04.3
bash install.sh