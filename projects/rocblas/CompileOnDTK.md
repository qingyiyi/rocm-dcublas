# Compiling rocBLAS on DTK

*Haowei Li, LPSCS, ISCAS*

- Tensile & rocBLAS对应的rocm版本：rocm-7.2.3
- dtk版本：dtk-25.04.3

## hipBLASlt

该版本rocBLAS至少需要1.2版本的hipBLASlt。尝试大编译最新版的hipBLASlt的下场就是吃大编。而且dtk本身也有个hipBLASlt，从工程角度来说还是适配目标hipBLASlt比较合适。修改CMakeLists.txt，把hipBLASlt的版本号限制去掉，然后强行编译，按报错信息，对照hipBLASlt的头文件魔改代码，直到跑通为止。

应该只用改`hipblaslt_host.cpp`。可以参考我在rocblas根目录的`hipblaslt_host.cpp.ref`。

## Tensile

rocBLAS需要Tensile，在install rocblas的过程中会执行下载，编译Tensile的步骤。

### 无法联网下载Tensile

常规办法是手动下载Tensile，装所需的wheel，指定rocblas的本地tensile路径并安装。懒人办法是在可以联网的实验室的V100平台上install rocblas，让脚本自行下载tensile。tensile下载好以后掐掉进程（常理而言你不需要主动掐掉，编着编着自己就死了），打包rocblas，拷到z100平台上继续后续编译。

### Msgpack

已安装MsgPack于用户目录。如提示找不到MsgPack，检索CMakefiles文件，找到`if(TENSILE_USE_MSGPACK)`，修改下面的`find_package(...)`。加上：`PATHS /public/home/iscaslpscs2/local/lib64/cmake/msgpack-cxx`。注意语法，放在`REQUIRED`/`CONFIG`后，`NAMES`前。

Msgpack默认编译需要boost，最好装上。如果此处规避了boost，后面编译的时候还是会遇到调用boost头文件的情况。所以早晚得装。

### 找不到amdclang和amdclang++

替换成hipcc。

### 找不到支持的ISA列表

1. 编译过程中遇到warning：`UserWarning: Did not detect SupportedISA: [(8, 0, 3), (9, 0, 0), (9, 0, 6), (9, 0, 8), (9, 0, 10), (9, 4, 2), (9, 5, 0), (10, 1, 0), (10, 1, 1), (10, 1, 2), (10, 3, 0), (10, 3, 1), (10, 3, 2), (11, 0, 0), (11, 0, 1), (11, 0, 2), (11, 0, 3), (11, 5, 0), (11, 5, 1), (12, 0, 0), (12, 0, 1)]`，找到`Common.py`，在`returncode = detectGlobalCurrentISA()`下面加一行：globalParameters["CurrentISA"] = (9,0,6)，手动指明当前ISA即可解决。
2. 生成kernel的时候提示ISA不支持，在生成kernel前加上`globalParameters["AsmCaps"][(9, 0, 6)]["SupportedISA"] = True`即可。我把这行添加在`KernelWraiter.py`的`class KernelWriter(...)的def __init__(...)`中。
3. 提示当前架构不支持部分硬件特性，导致kernel无法生成：这是新版Tensile实际测试汇编代码可用性出现错误导致的。修改`Common.py`的`def GetAsmCaps(...)`函数，令测试汇编代码的分支为假，直接`return cachedAsmCaps[isaVersion]`

### 生成kernel链接阶段错误

`Command: /public/software/compiler/dtk/dtk-25.04.3/bin/hipcc -target amdgcn-amd-amdhsa -Xlinker --build-id -o /public/home/iscaslpscs2/rocm-7.2.3/projects/rocblas/build/release/library/src/build_tmp/TENSILE/assembly/Cijk_Ailk_Bjlk_DB_MT64x64x4_SN_APM1_AF0EM1_AF1EMoKH4_bBKvoqbfDB3XGXJXj0HJsSh08KfBp4aRsueYOE=.co /public/home/iscaslpscs2/rocm-7.2.3/projects/rocblas/build/release/library/src/build_tmp/TENSILE/assembly/Cijk_Ailk_Bjlk_DB_MT64x64x4_SN_APM1_AF0EM1_AF1EMoKH4_bBKvoqbfDB3XGXJXj0HJsSh08KfBp4aRsueYOE=.o
returned non-zero exit status  1
b"dcc: warning: argument unused during compilation: '-L/public/software/compiler/dtk/dtk-25.04.3/hip/lib' [-Wunused-command-line-argument]\ndcc: warning: argument unused during compilation: '-L/public/software/compiler/dtk/dtk-25.04.3/lib' [-Wunused-command-line-argument]\ndcc: warning: argument unused during compilation: '-L/public/software/compiler/dtk/dtk-25.04.3/llvm/bin/../lib/clang/17.0.0/lib/linux' [-Wunused-command-line-argument]\nld.lld: error: unable to find library -lpthread\nld.lld: error: unable to find library -lm\nld.lld: error: unable to find library -lrt\nld.lld: error: unable to find library -lamdhip64\nld.lld: error: unable to find library -lclang_rt.builtins-x86_64\ndcc: error: ld.lld command failed with exit code 1 (use -v to see invocation)\n"`

解决方案：修改`KernelWriterAssembly.py`的`def getLinkCodeObjectArgs(...)`函数，将所使用的编译器`assembler`改为`clang++`。

### 生成kernel链接后打包成.co文件错误

`File "/public/home/iscaslpscs2/rocm-7.2.3/projects/rocblas/build/release/virtualenv/lib/python3.8/site-packages/Tensile/BuildCommands/SharedCommands.py", line 60, in compressCodeObject
out = subprocess.check_output(args, stderr=subprocess.STDOUT)
File "/public/home/iscaslpscs2/app/Python3.8/lib/python3.8/subprocess.py", line 411, in check_output
return run(*popenargs, stdout=PIPE, timeout=timeout, check=True,
File "/public/home/iscaslpscs2/app/Python3.8/lib/python3.8/subprocess.py", line 512, in run
raise CalledProcessError(retcode, process.args, output=stdout, stderr=stderr)
subprocess.CalledProcessError: Command '['/public/software/compiler/dtk/dtk-25.04.3/llvm/bin/clang-offload-bundler', '--compress', '--type=o', '--bundle-align=4096', '--targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx906', '--input=/dev/null', '--input=/public/home/iscaslpscs2/rocm-7.2.3/projects/rocblas/build/release/library/src/build_tmp/TENSILE/assembly/TensileLibrary_Type_CC_Contraction_l_Ailk_BjlkC_Cijk_Dijk_gfx906.co.raw', '--output=/public/home/iscaslpscs2/rocm-7.2.3/projects/rocblas/build/release/Tensile/library/TensileLibrary_Type_CC_Contraction_l_Ailk_BjlkC_Cijk_Dijk_gfx906.co']' returned non-zero exit status 1. `

修改`SharedCommands.py`的`def compressCodeObject(...)`函数，删去`--compress`。

### msgpack找不到boost

`/public/home/iscaslpscs2/local/include/msgpack/sysdep.hpp:102:10: fatal error: 'boost/predef/other/endian.h' file not found`

解决方案：安装boost。boost已安装在`/public/home/iscaslpscs2/app/boost`，不应该遇到该问题。如遇到，请检查环境变量路径，或者再装一遍。

## 其他说明
1. Hygon DCU Z100对应gfx906架构，请在编译rocblas时仅指定编译该架构。
2. 记得`module avail`查询dtk列表，然后`module load`新版dtk。
