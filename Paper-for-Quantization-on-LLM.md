### 1. "Integer or Floating Point? New Outlooks for Low-Bit Quantization on Large Language Models", 2025
<img width="478" height="308" alt="image" src="https://github.com/user-attachments/assets/ba6e4bb6-50a0-4b57-b2f1-a546fa6d9fb7" />

一般而言，芯片面积和比特位成正比，即 $Area(\mu m^2) \propto O(bits^2)$，但是从上图可以看到，在8bits时，int的MAC面积相比于16bits没有线性下降，而是和fp8的MAC面积基本持平。

<img width="486" height="339" alt="image" src="https://github.com/user-attachments/assets/3851f442-fb53-4d8b-9463-fffbc05f25af" />

<img width="509" height="470" alt="image" src="https://github.com/user-attachments/assets/9e8b6e0f-731d-4ef6-9e88-4c90d79e2254" />

在对激活进行量化时，采用FP8量化MSE误差比INT8低，而对weight量化时，则采用INT8量化MSE误差比FP8低。