# Constraint-Based-Bayesian-Optimization-for-Resource-Limited-Image-Restoration-Neural-Networks

## Overview
Deploying image super-resolution networks on resource-limited devices requires maintaining reconstruction quality against inference latency. However, most single super-resolution networks account only for the image restoration quality. To address this issue we formulated this problem as a black-box constrained Bayesian Optimization (cBO) problem. Our objective is to maximize Structural Similarity Index (SSIM) subject to a strict maximum latency of 12.4ms. The search space consists of the learning rate, upscaling factor and the inference precision (fp16). We model the SSIM and latency using two independent Gaussian Process (GP) surrogate models along with the qLogNoisyExpectedImprovement acquisition function. The candidate produced was evaluated on a pre-trained Cascading Residual Network (CARN). Across the 20 iterations per 3 seeds, cBO consistently identified configurations within the feasible region, though it only found 18 feasible configurations within the first seed. cBO achieved a peak feasible SSIM of 0.8633 at a latency of 11.59ms. Across the 3 seeds, cBO found the best parameters to be a learning rate of 0.000316, an upscaling factor of 3, and the fp16 enabled True. In contrast, standard Bayesian Optimization (BO) failed to identify any feasible configurations to satisfy the constraint, as it focused solely on maximizing the SSIM without accounting for latency. These results show that including the latency constraint into the search process narrows the evaluation budget towards viable configurations in feasible region rather than focusing on infeasible candidates.

## Problem Formulation
To solve the problem presented in this research paper, we formulated the problem as a black-box constrained optimization problem that maximizes the SSIM. As such, let x represent a vector of hyperparameters: 
x = [l s f]
where:
l represents the learning rate. It acts as the continuous knob which influences the SSIM.
s represents the scale, the upscaling factor which determines which pretrained CARN model will be loaded. It influences both the SSIM and the latency.
f represents the use_fp16 parameter. This is a Boolean value which determines whether the model will run in half precision at inference. However, for training it is always set to false. It influences latency at the cost of the SSIM.
Using the vector x, we can denote f(x) as the validation SSIM obtained after fine tuning the CARN model for 10 epochs with the configurations in x. We will also denote g(x) as the median GPU inference latency of the trained model on an input resolution size of 120px, 160px or 480px. With this information we can propose the problem as such:

Maximize z=f(x)
subject to  g(x) <= lmax
where lmax represents the maximum latency threshold calculated through the median latencies of each iteration to represent a resource-limited deployment budget. For this setup the lmax was calculated to be 12.4ms on a Google Colab Tesla T4 GPU on a 480 x 480 RGB input. 

## Analysis of Results

<img width="708" height="453" alt="Best Feasible SSIM against Evaluations" src="https://github.com/user-attachments/assets/0df2a3ca-b80f-44e0-acf4-2de3a6547adc" />

### Fig. 1: Best Feasible SSIM vs # of Evaluations

In this plot, cBO attained the higher average SSIM of ~0.8630, across the 3 seeds. It began diverging from the initial sample points and gradually increased reaching ~0.86 SSIM at the 10th evaluation, which is the 2nd iteration in its optimization. As BO found no feasible points, across the 20 iterations, there was no improvement, thus its convergence curve remained flat.

The best candidate found by cBO achieved a SSIM of 0.863279 and a latency of 11.631590ms. The corresponding vector input for the given results is denoted as:

x= [l=0.000316  s=3.0  f=True]


### Comparison of Best Feasible Candidates (BO vs. cBO)

| Method | Seed | Index | SSIM | Latency | Learning Rate | Scale | Use_Fp16 | Total Feasible Candidates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BO** | 1 | NaN | NaN | NaN | NaN | NaN | NaN | 0 |
| **BO** | 2 | NaN | NaN | NaN | NaN | NaN | NaN | 0 |
| **BO** | 3 | NaN | NaN | NaN | NaN | NaN | NaN | 0 |
| **cBO** | 1 | 13 | 0.862778 | 11.302251 | 0.000293 | 3.0 | True | 18 |
| **cBO** | 2 | 16 | 0.862864 | 11.850998 | 0.000274 | 3.0 | True | 20 |
| **cBO** | 3 | 22 | 0.863279 | 11.631590 | 0.000316 | 3.0 | True | 20 |

Across two-thirds of all 20 additional iterations, cBO consistently found a feasible point within every iteration. However, within the first seed it only found 18 feasible points within the 20 iterations.  In contrast, BO failed to find any feasible point across all 3 seeds. 

## Verification of Results

### Comparison of cBO Search vs. Verification Metrics

| Method | Search SSIM | Verified SSIM | Search Latency (ms) | Verified Latency (ms) | Learning Rate | Scale | Use_Fp16 | Feasible |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **cBO** | 0.863279 | 0.863253 | 11.594946 | 10.593434 | 0.000316 | 3.0 | True | True |

## Conclusion

We set out to find super-resolution settings that are accurate and also fast enough for a limited device. We did this by applying constrained Bayesian Optimization (BO) to CARN, with separate Gaussian Processes for SSIM and latency and a noise-aware acquisition function.This paper made three contributions. First, we built a BoTorch pipeline that models SSIM and latency separately. Second, we compared it with standard BO on the Kaggle Image Super-Resolution dataset, with the same starting points and the same budget. Third, we provided a reproducible Colab setup that measures GPU latency carefully and accounts for noise.The results favor constrained BO. With a latency limit of 12.4 ms on a Tesla T4, its best feasible setting reached an SSIM of 0.8633 at 11.63 ms (learning rate 3.16e-4, scale 3, FP16). Averaged over three seeds, its best settings scored 0.8630 SSIM at 11.59 ms, and 58 of its 60 suggestions (96.7%) met the limit. It reached about 0.86 SSIM by its 10th evaluation, just two steps after the 8 shared starting points. Standard BO found no feasible setting in any seed, so it has no feasible SSIM to compare. The best setting also passed the limit when we re-tested it, with an SSIM of 0.8633 at 10.59 ms.


## Limitations
Throughout this research, we faced a few limitations.We timed latency on a shared Colab GPU, where speeds can vary between sessions. We tested one model, one dataset, and a small search space of three settings. We used only three seeds, 20 iterations, and 10 epochs of fine-tuning per setting.Two next steps follow. First, a multi-objective search that trades SSIM against parameter count would give a set of good options instead of one. Second, we should check the discovered settings on real mobile hardware, measuring latency on the device itself as AI Benchmark does, since a Colab GPU only stands in for the phones and embedded devices that motivate this work.
