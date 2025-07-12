## **Trion-CPU on Mac Installation Tutorial （Mac电脑上配置Triton-cpu指南）**



## **1. ```Mac```电脑配置**

```bash
Hardware Overview:

  Model Name:	MacBook Pro
  Model Identifier:	Mac16,8
  Model Number:	MX2J3ZP/A
  Chip:	Apple M4 Pro
  Total Number of Cores:	14 (10 performance and 4 efficiency)
  Memory:	24 GB
  System Firmware Version:	11881.121.1
  OS Loader Version:	11881.121.1
  Serial Number (system):	HM3QMGD27K
  Hardware UUID:	9D71090E-BB7C-542E-899A-EC7DF9726DF7
  Provisioning UDID:	00006040-001428221EA0801C
  Activation Lock Status:	Enabled
```

## **2. ```LLVM```+```Triton```源码安装**

### 2.1 OpenEuler社区LLVM-Project + Triton-cpu安装方法（**成功**）

> **【相关网址】**：（1）LLVM-project: https://gitee.com/openeuler/llvm-project.git; （2）Triton-cpu: https://gitee.com/openeuler/triton-cpu.git
>
> **【相关版本强制依赖】**：
>
> ```bash
> pip install setuptools>=40.8.0
> pip install wheel
> pip install cmake>=3.18,<4.0
> pip install ninja>=1.11.1
> pip install pybind11>=2.13.1
> pip install lit
> ```
>
> **【实测相关conda环境下相关软件版本】**：
>
> ```bash
> # packages in environment at /Users/chenglong/miniconda3/envs/LLVM_MLIR_py310:
> #
> # Name                    Version                   Build  Channel
> blas                      1.0                    openblas  
> bottleneck                1.4.2           py310hbda83bc_0  
> brotli-python             1.0.9           py310h313beb8_9  
> bzip2                     1.0.8                h80987f9_6  
> ca-certificates           2025.2.25            hca03da5_0  
> cmake                     3.31.6                   pypi_0    pypi
> contourpy                 1.3.1           py310h48ca7d4_0  
> cycler                    0.11.0             pyhd3eb1b0_0  
> filelock                  3.18.0                   pypi_0    pypi
> fonttools                 4.55.3          py310h80987f9_0  
> freetype                  2.13.3               h47d26ad_0  
> fsspec                    2025.5.1                 pypi_0    pypi
> jinja2                    3.1.6                    pypi_0    pypi
> jpeg                      9e                   h80987f9_3  
> kiwisolver                1.4.8           py310h313beb8_0  
> lcms2                     2.16                 he26ebf3_1  
> lerc                      4.0.0                h313beb8_0  
> libcxx                    17.0.6               he5c5206_4  
> libdeflate                1.22                 h80987f9_0  
> libffi                    3.4.4                hca03da5_1  
> libgfortran               5.0.0           11_3_0_hca03da5_28  
> libgfortran5              11.3.0              h009349e_28  
> libopenblas               0.3.29               hea593b9_0  
> libpng                    1.6.39               h80987f9_0  
> libtiff                   4.7.0                h91aec0a_0  
> libwebp-base              1.3.2                h80987f9_1  
> lit                       18.1.8                   pypi_0    pypi
> llvm-openmp               17.0.6               h2f17746_0  
> lz4-c                     1.9.4                h313beb8_1  
> markupsafe                3.0.2                    pypi_0    pypi
> matplotlib                3.10.0          py310hca03da5_0  
> matplotlib-base           3.10.0          py310h7ef442a_0  
> mpmath                    1.3.0                    pypi_0    pypi
> ncurses                   6.4                  h313beb8_0  
> networkx                  3.4.2                    pypi_0    pypi
> ninja                     1.11.1.4                 pypi_0    pypi
> numexpr                   2.10.1          py310h5d9532f_0  
> numpy                     1.26.4          py310h3b2db8e_0  
> numpy-base                1.26.4          py310ha9811e2_0  
> openjpeg                  2.5.2                hba36e21_1  
> openssl                   3.0.16               h02f6b3c_0  
> packaging                 24.2            py310hca03da5_0  
> pandas                    2.2.3           py310hcf29cfe_0  
> pillow                    11.1.0          py310h41ba818_1  
> pip                       25.1               pyhc872135_0  
> pybind11                  2.13.6                   pypi_0    pypi
> pyparsing                 3.2.0           py310hca03da5_0  
> python                    3.10.16              hb885b13_1  
> python-dateutil           2.9.0post0      py310hca03da5_2  
> python-tzdata             2025.2             pyhd3eb1b0_0  
> pytz                      2025.2          py310hca03da5_0  
> readline                  8.2                  h1a28f6b_0  
> setuptools                78.1.1          py310hca03da5_0  
> six                       1.17.0          py310hca03da5_0  
> sqlite                    3.45.3               h80987f9_0  
> sympy                     1.13.1                   pypi_0    pypi
> tk                        8.6.14               h6ba3021_0  
> torch                     2.6.0                    pypi_0    pypi
> tornado                   6.5.1           py310h80987f9_0  
> triton                    3.0.0                    pypi_0    pypi
> typing-extensions         4.14.1                   pypi_0    pypi
> tzdata                    2025a                h04d1e81_0  
> unicodedata2              15.1.0          py310h80987f9_1  
> wheel                     0.45.1          py310hca03da5_0  
> xz                        5.6.4                h80987f9_1  
> zlib                      1.2.13               h18a0788_1  
> zstd                      1.5.6                hfb09047_0  
> ```

#### 2.1.1 源码安装LLVM-Project (openEuler社区LLVM-Project，版本19)

```bash
git clone https://gitee.com/openeuler/llvm-project.git -b dev_19.1.7
cd llvm-project
mkdir build
mkdir install
cd build
cmake -G Ninja -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON ../llvm -DLLVM_ENABLE_PROJECTS="clang;clang-tools-extra;mlir;llvm;lld" -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" -DCMAKE_INSTALL_PREFIX=/Users/chenglong/workspace/Deps/llvm-project-openEuler/install -DCMAKE_OSX_SYSROOT=$(xcrun --show-sdk-path)
ninja -j10
ninja -j10 install
```

#### 2.1.2 设置环境变量

```bash
source set_env.sh
```

其中```set_env.sh```为： 

```bash
#!/bin/bash

# LLVM & Clang 环境变量配置 
export SDKROOT=$(xcrun --show-sdk-path)

# 如果手动编译安装 LLVM
export LLVM_BUILD_DIR=/Users/chenglong/workspace/Deps/llvm-project-openEuler/install
export PATH=$LLVM_BUILD_DIR/bin:$PATH
export LD_LIBRARY_PATH=$LLVM_BUILD_DIR/lib:$LD_LIBRARY_PATH
```

测试安装是否成功，编译并运行下面代码：

```c++
// test.cpp
#include <iostream>
using namespace std;

int main(){
    cout << "Hello World!" << endl;
    return 0;
}
```

编译并运行：

```bash
(LLVM_MLIR_py310) chenglong@chenglongs-MacBook-Pro Deps % clang++ -o test.exe test.cpp
(LLVM_MLIR_py310) chenglong@chenglongs-MacBook-Pro Deps % ./test.exe                  
Hello World!
```

> **注意**: 以上```SDKROOT```如果不设置，则会导致编译出现如下错误，这是因为从源码安装的llvm找不到相关的系统库（Mac电脑不会默认加载相关的系统库，需要手动设置）
>
> ```BASH
> (LLVM_MLIR_py310) chenglong@chenglongs-MacBook-Pro Deps % clang++ -o test.exe test.cpp
> test.cpp:1:10: fatal error: 'iostream' file not found
>     1 | #include <iostream>
>       |          ^~~~~~~~~~
> 1 error generated.
> ```
>
> 

#### 2.1.3 安装```Triton-CPU``` （源码安装）

```bash
git clone https://gitee.com/openeuler/triton-cpu.git
cd triton-cpu
git submodule init
git submodule update
export LLVM_INCLUDE_DIRS=$LLVM_BUILD_DIR/include
export LLVM_LIBRARY_DIR=$LLVM_BUILD_DIR/lib
export LLVM_SYSPATH=$LLVM_BUILD_DIR
export PATH=$LLVM_BUILD_DIR/bin:$PATH
export TRITON_BUILD_WITH_CLANG_LLD=true
pip install -e python
```

> **注意**：直接安装后，运行Triton代码会报错，主要有以下几类：
>
> **（1）```FileNotFoundError: [Errno 2] No such file or directory: 'lscpu'```(位于```triton-cpu/python/triton/language/sme_matrix.py", line 11```)**
>
> **解决方法**：Mac电脑上查看cpu信息不是采用的```lscpu```，因此粗暴解决方案```1```是如下所示直接注释掉两行，同时设置```HAVE_SME=False```(Mac M4当前CPU无sme单元)，优雅解决方式是考虑Mac-Linux跨平台性，检测平台如果为```Mac```，则采用```2```
>
> ```python
> # 1. 粗暴解决方法
> #CPU_INFO = subprocess.run(["lscpu"], stdout=subprocess.PIPE, text=True).stdout
> #HAVE_SME = CPU_INFO.find("sme") != -1
> HAVE_SME=False
> ```
>
> 
>
> ```python
> # 2. 优雅解决方案
> # 原始代码（```triton-cpu/python/triton/language/sme_matrix.py```第11行）
> CPU_INFO = subprocess.run(["lscpu"], stdout=subprocess.PIPE, text=True).stdout
> 
> # 替换为 macOS 兼容版本
> import platform
> if platform.system() == 'Darwin':
>     # 获取 Apple Silicon CPU 信息
>     cpu_info = subprocess.run(["sysctl", "-n", "machdep.cpu"], 
>                              stdout=subprocess.PIPE, text=True)
>     if cpu_info.returncode != 0:
>         # 备用方案
>         cpu_info = subprocess.run(["sysctl", "hw"], 
>                                  stdout=subprocess.PIPE, text=True)
>     CPU_INFO = cpu_info.stdout
> else:
>     # 保留原始 Linux 逻辑
>     CPU_INFO = subprocess.run(["lscpu"], 
>                              stdout=subprocess.PIPE, text=True).stdout
> HAVE_SME = CPU_INFO.find("sme") != -1
> ```
>
> **（2）```ld: library 'gcc' not found```(位于```triton-cpu/python/triton/runtime/build.py", line 95```)**
>
> **解决方法**：这是由于当前构建动态库的python代码```build.py```中如果环境变量没有设置```CC```则默认采用系统的```gcc```编译器构建，由于Mac OS的```gcc```实际上是系统自带的```clang```，这导致```gcc```相关的一些选项和实际```clang```编译选项不一致，因此解决方案分为两种：
>
> ```python
> # 方案一：改变代码逻辑为如果环境变量CC未设置，则默认选择clang
> # 原始代码line 36, triton-cpu/python/triton/runtime/build.py
> cc = os.environ.get("CC")
> 
> # 修改为：
> cc = os.environ.get("CC", "clang")
> ```
>
> ```bash
> # 方案二：设置环境变量CC为clang (优先选择)
> export CC=clang
> ```
>
> **（3）```fatal error: \'omp.h\' file not found``` (位于```/var/folders/kf/9ysb2hbj16x0nv33ybxd89mr0000gn/T/tmpcilii9un/main.cpp:9:10```)**
>
> **解决方法**：当前triton代码设计不太鲁棒，不会自动检测是否有开启```openmp```，总是保持默认开启，否则就会报错，解决方法也有两种，一种是直接通过环境变量```TRITON_DISABLE_OPENMP```关闭```openmp```，一种是设置环境变量```TRITON_LOCAL_LIBOMP_PATH```给出```openmp```的安装路径，开启```openmp```。
>
> ```bash
> # 方案一：通过程序自带环境变量openmp，采用单线程计算
> export TRITON_DISABLE_OPENMP=1
> 
> # 方案二：设置程序自带环境变量，给出安装的openmp路径(通过brew install libomp安装后，路径位于/opt/homebrew/opt/libomp)
> export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
> export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"
> export TRITON_LOCAL_LIBOMP_PATH=/opt/homebrew/opt/libomp
> ```
>
> 

#### 2.1.4 运行测试

```bash
export TRITON_DISABLE_OPENMP=1   # 代表不使用openmp多线程
export TRITON_DISABLE_LINE_INFO=1
python3 python/tutorials/01-vector-add.py
```

如果输出如下内容，代表安装triton-cpu成功。

```bash
tensor([0.5151, 1.6826, 0.9153,  ..., 0.9852, 1.2714, 1.8192])
tensor([0.5151, 1.6826, 0.9153,  ..., 0.9852, 1.2714, 1.8192])
The maximum difference between torch-cpu and triton-cpu is 0.0
The maximum difference between torch-cpu-tiled and triton-cpu is 0.0
vector-add-performance (CPU_BLOCK_SIZE=128, GPU_BLOCK_SIZE=1024):
           size  TritonCPU  TritonCPU (hooks)  TritonCPUTiled  TritonCPUTiled (hooks)  TritonCPUTiled (tuned, hooks)  TritonCPUTiled (autotuned, hooks)    TorchCPU
0        4096.0   0.604635           6.938450        0.635244                8.078901                      10.170088                          12.287995    2.180464
1        8192.0   1.320989          11.397574        1.580247               13.107202                      16.049625                           6.590061    3.899716
2       16384.0   1.989275          12.752678        2.131252               22.048691                      19.025355                          20.695580    7.735295
3       32768.0   3.369200          16.702753        4.373100               16.703446                      24.073465                          20.832637   13.797054
4       65536.0   8.093611          17.822821        7.831662               25.644245                      23.983158                          32.319566   23.215708
5      131072.0  10.144761          24.354148       10.582769               24.512036                      26.734384                          30.615350   45.207636
6      262144.0  14.405167          24.028418       16.204652               24.504209                      24.291336                          19.084333   75.498671
7      524288.0  16.762332          19.873006       20.789611               26.705901                      20.738215                          27.736070  115.528599
8     1048576.0  19.703132          25.332562       24.559979               20.867185                      25.090552                          20.543529  132.684939
9     2097152.0  23.312483          28.503047       26.485713               24.657268                      27.340545                          25.967574  163.457953
10    4194304.0  28.341887          24.967642       27.338065               23.706856                      28.313316                          28.407873  156.898563
11    8388608.0  25.342690          24.211729       27.337753               28.749648                      27.363451                          28.609044  198.156088
12   16777216.0  28.308841          26.209564       27.842632               26.217531                      23.215261                          31.603361  200.591025
13   33554432.0  27.541728          27.552879       31.368240               27.412118                      30.416274                          31.497883  192.407626
14   67108864.0  27.263441          27.807701       30.306339               28.808269                      30.600089                          27.288115  205.581675
15  134217728.0  24.149607          25.300762       27.516398               25.569391                      28.794880                          28.666752  227.691341
```



---

### 2.2 ```Triton-cpu(Github) + LLVM-Project(github)```官方版本安装（亲测在```Mac``上会因为各种```Backend```原因导致失败，因此当前未走通，**暂时放弃**）

#### 2.2.1 源码安装LLVM-Project (官网LLVM-Project)

> **安装步骤**如下（注意当前Triton版本对LLVM的版本有一定要求，最好采用如下Triton-cpu中```README.md```所示中的commit id对应的llvm-project版本）
>
> 假设安装目录为：```/Users/chenglong/workspace/Deps/llvm-project/install```
>
> ----
>
> **README.md**: https://github.com/triton-lang/triton-cpu/blob/main/README.md
>
> ##### Building with a custom LLVM
>
> Triton uses LLVM to generate code for GPUs and CPUs.  Normally, the Triton build
> downloads a prebuilt LLVM, but you can also build LLVM from source and use that.
>
> LLVM does not have a stable API, so the Triton build will not work at an
> arbitrary LLVM version.
>
> 1. Find the version of LLVM that Triton builds against.  Check
>    `cmake/llvm-hash.txt` to see the current version. For example, if it says:
>        49af6502c6dcb4a7f7520178bd14df396f78240c
>
> This means that the version of Triton you have builds against [LLVM](https://github.com/llvm/llvm-project) 49af6502.
>
> 2.`git checkout` LLVM at this revision. Optionally, make additional modifications to LLVM.

```bash
git clone https://github.com/llvm/llvm-project.git
cd llvm-project
git checkout adba14acea99cc6a17d837763a3248c9d4a2fadf
git switch -c LLVM4Triton
mkdir build
mkdir install
cd build
cmake -G Ninja -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON ../llvm -DLLVM_ENABLE_PROJECTS="clang;clang-tools-extra;mlir;llvm;lld" -DLLVM_TARGETS_TO_BUILD="AArch64" -DCMAKE_INSTALL_PREFIX=/Users/chenglong/workspace/Deps/llvm-project/install -DCMAKE_OSX_SYSROOT=$(xcrun --show-sdk-path)
ninja -j8
ninja -j8 install
```

#### 2.2.2 设置环境变量

```bash
source set_env.sh
```

其中```set_env.sh```为： 

```bash
#!/bin/bash

# LLVM & Clang 环境变量配置 
export SDKROOT=$(xcrun --show-sdk-path)

# 如果使用 Homebrew 安装的 LLVM
#export PATH="/usr/local/opt/llvm/bin:$PATH"
#export LDFLAGS="-L/usr/local/opt/llvm/lib -Wl,-rpath,/usr/local/opt/llvm/lib"
#export CPPFLAGS="-I/usr/local/opt/llvm/include"

# 如果手动编译安装 LLVM
export LLVM_HOME=/Users/chenglong/workspace/Deps/llvm-project/install
export PATH=$LLVM_HOME/bin:$PATH
export LD_LIBRARY_PATH=$LLVM_HOME/lib:$LD_LIBRARY_PATH
```

测试安装是否成功，编译并运行下面代码：

```c++
// test.cpp
#include <iostream>
using namespace std;

int main(){
    cout << "Hello World!" << endl;
    return 0;
}
```

编译并运行：

```bash
(LLVM_MLIR_py310) chenglong@chenglongs-MacBook-Pro Deps % clang++ -o test.exe test.cpp
(LLVM_MLIR_py310) chenglong@chenglongs-MacBook-Pro Deps % ./test.exe                  
Hello World!
```

> **注意**: 以上```SDKROOT```如果不设置，则会导致编译出现如下错误，这是因为从源码安装的llvm找不到相关的系统库（Mac电脑不会默认加载相关的系统库，需要手动设置）
>
> ```BASH
> (LLVM_MLIR_py310) chenglong@chenglongs-MacBook-Pro Deps % clang++ -o test.exe test.cpp
> test.cpp:1:10: fatal error: 'iostream' file not found
>     1 | #include <iostream>
>       |          ^~~~~~~~~~
> 1 error generated.
> ```
>
> 

#### 2.2.3 安装```Triton-CPU``` （源码安装） - 失败

```bash
git clone https://github.com/triton-lang/triton-cpu.git
cd triton-cpu
LLVM_INCLUDE_DIRS=$LLVM_HOME/include LLVM_LIBRARY_DIR=$LLVM_HOME/lib LLVM_SYSPATH=$LLVM_HOME pip install -e python
```

\* **当前安装失败**，```triton```和```triton-cpu```均尝试过。

---

## **3. 参考资料**

[1] https://gitee.com/openeuler/triton-cpu

[2] https://github.com/triton-lang/triton

[3] https://github.com/triton-lang/triton-cpu

[4] DeepSeek R1: https://chat.deepseek.com/

