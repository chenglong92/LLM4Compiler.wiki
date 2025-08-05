### 1. "Integer or Floating Point? New Outlooks for Low-Bit Quantization on Large Language Models", 2025
<img width="478" height="308" alt="image" src="https://github.com/user-attachments/assets/ba6e4bb6-50a0-4b57-b2f1-a546fa6d9fb7" />

一般而言，芯片面积和比特位成正比，即 $Area(\mu m^2) \propto O(bits^2)$，但是从上图可以看到，在8bits时，int的MAC面积相比于16bits没有线性下降，而是和fp8的MAC面积基本持平。

<img width="486" height="339" alt="image" src="https://github.com/user-attachments/assets/3851f442-fb53-4d8b-9463-fffbc05f25af" />

<img width="509" height="470" alt="image" src="https://github.com/user-attachments/assets/9e8b6e0f-731d-4ef6-9e88-4c90d79e2254" />

在对激活进行量化时，采用FP8量化MSE误差比INT8低，而对weight量化时，则采用INT8量化MSE误差比FP8低。

### 2. "Large Language Models (LLMs): Quantization", 2025

<img width="547" height="311" alt="image" src="https://github.com/user-attachments/assets/8eae9fd1-62e1-484d-b865-4c7be3289cbb" />

QAT VERSUS PQT

<img width="952" height="652" alt="image" src="https://github.com/user-attachments/assets/4adb59e1-4430-41f5-bef0-f54a329bf7e1" />

Transformer模型的量化精度示例（mixed-precision）

<img width="438" height="367" alt="image" src="https://github.com/user-attachments/assets/4a461fe2-95cf-4b0b-9f20-d0abdd34d1e2" />

Quantization分为```per-tensor```, ```per-group```, ```per-token```和```per-channel```四级量化粒度，其中：
* ```per-tensor```: 直接对整个tensor如activation - $\mathbf{X}$或者 weight - $\mathbf{W}$采用相同的Quantization parameters($S$, $Z$); - 实现简单；
* ```per-group```: 选择整个tensor的一定范围的行或者列为一组，分别采用相同的Quantization parameters;
* ```per-token```: 每一个token为单位，针对activation的每一行选择相同的Quantization parameters；
* ```per-channel```: 每一个channel为单位，针对weight的每列选择相同的Quantization parameters.
其中AWQ主要是针对```per-token```和```per-channel```开展。


**（1）GPTQ(Gradient Post-Training Quantization)**
```Targets```: **Floating-point** weight parameters -> quantized **intergers**.
```Method Procedures```: 
 * (a) Cholesky decomposition of the Hessian inverse matrix;  (通过评估模型输出对weight变化的敏感度指导量化设计)
 * (b) batched weight matrix columns; 
 * (c) for each column: 
   * (c1) 将floating-point value - $w_{fp}$转换成低精度整数$w_{int}$；
   * (c2) 计算quantization error - $err = |w_{fp} - w_{int}|$； 
   * (c3) 在当前block内考虑以上err更新weight；
 * (d) 进一步更新剩余weights，进行精度补偿，通过iterative process保证整个weight matrix获得高精度更新 
<img width="483" height="332" alt="image" src="https://github.com/user-attachments/assets/3574ec1e-b680-4e1f-8020-6d1552168c01" />
<img width="483" height="332" alt="image" src="https://github.com/user-attachments/assets/ecf94702-879f-4e21-87ee-59c7ea79fdb2" />
<img width="478" height="546" alt="image" src="https://github.com/user-attachments/assets/2fa25dcc-3e23-4aae-a19c-c35433c3305f" />

**（2）AWQ（Activation-aware Weight Quantization）**
<img width="497" height="264" alt="image" src="https://github.com/user-attachments/assets/1de05b86-60c1-4d17-b912-286693336115" />
<img width="473" height="481" alt="image" src="https://github.com/user-attachments/assets/49118c97-85ab-488f-bf17-db6cbb6ef1b6" />


**（3）SmoothQuant**
```target```: 聚焦解决activation的wide dynamic range.
<img width="463" height="438" alt="image" src="https://github.com/user-attachments/assets/150e979b-cfc1-4da6-96ef-a1b43b80b5d4" />

**（4）Block Quant**

