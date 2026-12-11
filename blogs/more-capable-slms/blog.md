---
title: Transfer Specialization and Capabilities from an LLM to a Faster SLM
excerpt: How I experimented with SFT, LoRA/QLoRA, and sequence-level knowledge distillation to transfer specialized knowledge from LLM to SLM.
date: 2026-12-09
readTime: 10 min read
bannerImage: 0-finetuning-distillation.png
tags: AI Engineering, Fine-Tuning, Knowledge Distillation, LoRA, QLoRA, Groq, Python, AI
---

![Hero Finetuning](1-finetuning-distillation-hero.png)

## Hey there, fellow AI engineering explorers!

Have you ever wanted to experiment with training AI models, only to stop because you thought you needed a powerful GPU? 😅 That was me before I started exploring **fine-tuning and knowledge distillation**.

I have a modest **4 GB VRAM GPU** and access to `openai/gpt-oss-20b` through **Groq**, within its API limits. Many tutorials I came across assumed access to much larger GPUs. I wanted to find out how much I could learn and experiment with the hardware I already had.

It turns out you can do quite a bit if you choose compact models, keep sequences short, and pick techniques that fit your hardware.

In this post, I'll share what I learned while performing knowledge distillation experiments and fine-tuning SLMs on **Golang coding prompts**.

> Knowledge distillation is a widely used and legitimate machine learning technique. However, **not every model provider allows its API outputs to be used for training or improving other models**. Some providers restrict or prohibit using their proprietary model outputs to develop competing models, or require explicit permission.  
Before using any model as a teacher, always review its license, API Terms of Service, and applicable usage policies. The code examples and models used in this experiment are for educational purposes only.  
**Always respect model licenses, provider policies, applicable laws, and intellectual property rights when conducting distillation experiments.**

---

## Before We Dive In: How Does a Model Learn?

Think of a language model as a machine with a huge collection of adjustable knobs called **parameters (weights)**. These weights influence how the model processes information and generates responses.

Training adjusts those weights to make the model's predictions more accurate.

### Tokens, logits, and training loss

Models don't read text exactly as we do. A small program called a **tokenizer** breaks text into smaller pieces called tokens. These might be whole words, parts of words, or punctuation. It then converts them into numbers called **token IDs**.

The model processes those IDs in sequence and produces scores for the next token, called **logits**. These scores represent how likely each possible next token is.

During normal language-model training, the model predicts the next token and compares its prediction with the expected token using a method called **cross-entropy (CE) loss**. The weights are then tuned to reduce this loss. 

In my experiments, the teacher provides generated text, so I train the student using CE loss on those generated sequences.

### Why Does Training Need More GPU VRAM Than Inference?

![Inference vs Training GPU Usage](2-inference-vs-training-vram-usage.png)
Running a model to generate an answer (**inference**) is much lighter than training it. Training needs extra memory because the model must keep information required to calculate gradients and update its weights.

The main memory consumers include:

- **Model weights:** The parameters of the model.
- **Gradients:** Values used to determine how trainable weights should change.
- **Optimizer states:** Extra values maintained by optimizers such as AdamW.
- **Activations:** Intermediate results saved during the forward pass so the model can calculate gradients during the backward pass.

This is why training can require noticeably more VRAM than inference. On a 4 GB GPU, even a small model can run out of memory if the batch size or sequence length is too large.

---

## 1. Fine-Tuning: SFT and PEFT (LoRA & QLoRA)

When adapting an existing model to a specific task, I focused on two questions:

1. What examples should the model learn from?
2. Which model parameters should we update?

These lead to two important concepts: **Supervised fine-tuning (SFT)** and **Parameter-Efficient fine-tuning (PEFT)**.

### Supervised fine-tuning (SFT)

Think of SFT as learning from an answer key.

You provide examples containing an input and its expected response. For example:

- **Input:** Write a Go function to sort a list of integers.
- **Expected response:** A working Go implementation of the sorting function.

During training, the model predicts the response token by token. Its predictions are compared with the expected tokens using CE loss, and its trainable weights are updated.

We often mask the input or prompt tokens by setting their labels to `-100`. This tells the training loss to ignore those positions and focus on learning the expected response.

### Parameter-Efficient fine-tuning (PEFT): LoRA and QLoRA

Full fine-tuning updates all the model's weights. That can require a lot of memory and produce large checkpoints.

**PEFT** reduces this cost by keeping the original model weights frozen and training a smaller set of additional parameters.

Two popular approaches are:

- **LoRA (Low-Rank Adaptation):** Instead of updating large weight matrices directly, LoRA adds small trainable matrices to selected model layers. These are commonly called adapters. In my experiment, I used attention projections such as `q_proj`, `k_proj`, `v_proj`, and `o_proj`. The rank `r` controls the size of the trainable matrices, while `lora_alpha` controls their scaling.
- **QLoRA (Quantized LoRA):** QLoRA loads the frozen base model in a lower-precision format, such as 4-bit NF4, and trains LoRA adapters on top. This reduces the memory needed for the base model's weights. It does not remove the memory needed for activations, gradients, and optimizer states.

Here is a quick comparison:

| Approach | What It Updates | Memory Impact |
| --- | --- | --- |
| Full fine-tuning | All model weights | Highest training memory and checkpoint size |
| LoRA | Small adapter matrices; base weights stay frozen | Fewer trainable parameters and smaller adapter files |
| QLoRA | LoRA adapters on a quantized base model | Lower memory use for base weights |

---

## 2. Knowledge Distillation: Learning from a Teacher Model

Fine-tuning adapts a model using training examples. **Knowledge distillation** takes a different approach: instead of researchers collecting data from different sources to build a training dataset, a larger or more capable **teacher** model provides supervision for training a smaller **student** model.

Think of it as learning from an experienced developer. Instead of figuring everything out from scratch, you study examples produced by someone with more experience.

There are different ways to transfer knowledge from a teacher. One useful broad classification is:

- **Response-based distillation:** The student learns from the teacher's outputs.
- **Feature-based distillation:** The student learns from intermediate representations inside the teacher.
- **Relation-based distillation:** The student learns relationships between representations or examples.

My experiments focus on response-based distillation because I use the teacher's generated text as the training target.

### Word-Level and Sequence-Level Distillation

Within output-based distillation for language generation, two useful approaches are **word-level distillation** and **sequence-level distillation**. They differ in what information the student receives from the teacher.

#### A. Word-level distillation: Learning from token probabilities

At each generation step, the teacher provides a probability distribution over possible next tokens. The student is trained to match that distribution.

For example, given the beginning of a response, the teacher might assign:

| Possible next token | Teacher probability |
| --- | ---: |
| `func` | 0.80 |
| `package` | 0.15 |
| `type` | 0.05 |

The student learns from these probabilities, rather than being told that only one token is correct.

These are called **soft targets** because they preserve information about the teacher's alternative predictions. This approach commonly uses KL divergence loss between probability distributions.

But this method requires access to the teacher's token-level probabilities or logits.  

#### B. Sequence-level distillation: Learning from complete responses

Instead of transferring token probabilities, the teacher generates a complete response for a given prompt. The student then learns to reproduce that response.

For example:

- **Prompt:** Write a Go function to reverse a string.
- **Teacher response:** A complete Go implementation, including the relevant explanation or code.

The teacher's generated response becomes the student's training target. The student learns from the complete response, using token-level CE loss.

The important distinction is that **sequence-level describes the target supplied by the teacher**. The student still calculates its training loss token by token.

This approach is particularly practical when the teacher is accessed through an API and only returns generated text, not logits or token probabilities.

### On-Policy and Off-Policy Distillations
**Off-policy distillation**  
Here the student trains on sequences generated by the teacher's responses.  
  
**On-policy distillation**  
Here, the student trains on sequences that it generates itself during training, and the teacher scores each of the student's tokens.  
  
For a deeper look at these two approaches, see Kim and Rush's paper, [Sequence-Level Knowledge Distillation](https://aclanthology.org/D/D16/D16-1139/). For a practical discussion of off-policy and on-policy distillation, see the [AWS SageMaker distillation guide](https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-distillation.html).

### How SFT and Sequence-Level Distillation Fit Together

There is a small but important distinction here:

- **Sequence-level distillation** describes where the training targets come from: the teacher's generated responses.
- **SFT** describes the training approach: the student learns from prompt-and-response examples.
- **Cross-entropy loss** is the objective used to train the student on the target tokens.

So, sequence-level distillation is often implemented as SFT on teacher-generated responses.

I used this combination in my experiment. The experiments are also **off-policy**: the student trains on responses generated by the teacher, rather than generating its own responses and asking the teacher to score them.

### Local Teacher vs. Remote API Teacher

Working with a 4 GB GPU made the difference between local and remote teachers very clear.

- **Local distillation (`local_distillation`):** This is like being in a classroom with the teacher. Both the teacher and student run on one machine. I can generate teacher responses locally and use them to train the student. The downside is that both models share my limited GPU resources, so model size and generation length matter.
- **Remote distillation (`remote_distillation`):** This is like having the teacher on a phone call. I send prompts to `openai/gpt-oss-20b` through Groq and save its responses in a JSONL file. The remote teacher does not occupy my local GPU. I only receive its generated text, not its internal model information or token logits, so training the student on those responses is a practical choice.

---

![Experiment Setup Choices](3-experiment-setup-choices.png)

## 3. Walking Through My Code Examples

I organized the experiments into separate scripts instead of putting every line of code in this post. You can find the complete project here: [Model Distillation on GitHub](https://github.com/shakeelansari63/random_programs/tree/master/Model%20Distillation)

### Step 0: Checking CUDA Availability

Before loading any model, I check whether PyTorch can see my GPU.

The script [`1_test_gpu.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/1_test_gpu.py) checks CUDA availability, the number of GPUs, the active device, and its name.

```python
if torch.cuda.is_available():
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"Current Cuda Device: {torch.cuda.current_device()}")
    print(f"Cuda Device Name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
```

**Sample Output**
```bash
~ $ uv run 1_test_gpu.py 
CUDA available: True
Number of GPUs: 1
Current Cuda Device: 0
Cuda Device Name: NVIDIA GeForce RTX 3050 Laptop GPU
```


This is a basic environment check. It confirms that PyTorch can detect CUDA, but it does not guarantee that a complete training run will fit into the available VRAM.

### Local Sequence-Level Distillation (`local_distillation`)

For the local experiment, I used:

- **Teacher:** `Qwen/Qwen2.5-Coder-0.5B-Instruct` is a model from Qwen specialized in coding tasks and familiar with several programming languages.
- **Student:** `HuggingFaceTB/SmolLM-135M-Instruct` is a very small language model with no specialization. It has no specific knowledge of the **Golang** programming language. That's why I chose this model: to see whether it could learn something about Golang from the teacher model. 
- **Training prompts:** 20 Golang prompts
- **Test prompt:** The quick-sort question in `test_question`

The scripts are organized as follows:

1. **Baseline checks:** [`1_test_specialized_large_model.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/local_distillation/1_test_specialized_large_model.py) and [`2_test_small_model.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/local_distillation/2_test_small_model.py) test both models before training.
2. **Teacher-generated training data and student training:** [`3_sequence_level_distillation.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/local_distillation/3_sequence_level_distillation.py) freezes the teacher, generates responses of up to 48 new tokens, and trains the student using those responses.
3. **Testing the trained student:** [`4_test_distilled_model.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/local_distillation/4_test_distilled_model.py) loads the saved adapter and tests the student again.

For training, I used 4-bit NF4 quantization with LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`) on `q_proj`, `k_proj`, `v_proj`, and `o_proj`. I also enabled gradient checkpointing.

One important detail is that the teacher and student use different tokenizers. I therefore decode the teacher's generated tokens into text and tokenize that text again using the student's tokenizer.

The prompt tokens are masked with `-100`, so the loss focuses on the teacher's answer:

```python
answer_ids = student_tokenizer(
    teacher_text,
    add_special_tokens=False,
    return_tensors="pt"
).input_ids

input_ids = torch.cat([student_prompt_ids, answer_ids, eos], dim=1)

labels = input_ids.clone()
labels[:, :student_prompt_len] = -100
```

I trained for 15 epochs using AdamW with a learning rate of `2e-4`. The trained adapter is saved to `./qwen-coder-distilled-adapter`.

### Remote Sequence-Level Distillation with Groq (`remote_distillation`)

For the remote experiment, I kept the same student model but used a much larger teacher through Groq:

- **Teacher:** `openai/gpt-oss-20b` through Groq
- **Student:** `HuggingFaceTB/SmolLM-135M-Instruct`
- **Training prompts:** The same 20 Golang prompts

The pipeline is split into separate scripts:

1. **API client:** [`teacher_api.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/remote_distillation/teacher_api.py) reads `GROQ_API_KEY` from the environment, uses a backend-engineer system prompt, and retries transient failures with exponential backoff and jitter.
2. **Baseline checks:** [`1_test_remote_teacher.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/remote_distillation/1_test_remote_teacher.py) and [`2_test_small_model.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/remote_distillation/2_test_small_model.py) test the teacher and student before training.
3. **Collecting teacher responses:** [`3_extract_teacher_data.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/remote_distillation/3_extract_teacher_data.py) sends all 20 prompts to Groq and saves each prompt-response pair in `distill_train.jsonl`.
4. **Training the student:** [`4_finetune_student.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/remote_distillation/4_finetune_student.py) reads the saved data, formats the prompts using the student's chat template, and trains the student on the teacher's responses.
5. **Testing:** [`5_test_distilled_model.py`](https://github.com/shakeelansari63/random_programs/blob/master/Model%20Distillation/remote_distillation/5_test_distilled_model.py) loads the trained adapter and tests the student.

The data extraction script writes each response to JSONL and flushes the file after every record:

```python
f.write(json.dumps({"prompt": prompt, "response": answer}, ensure_ascii=False) + "\n")
f.flush()
time.sleep(0.5)
```

Saving the responses first means I can experiment with local training settings without repeatedly calling the API.

For training, I used 4-bit LoRA, 16 epochs, AdamW with a learning rate of `2e-4`, and a maximum sequence length of `1024`.

I also used gradient accumulation with `GRAD_ACCUM_STEPS = 4`. This lets the training loop accumulate gradients across four steps before updating the model:

```python
(loss / GRAD_ACCUM_STEPS).backward()

if step % GRAD_ACCUM_STEPS == 0:
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

This helps simulate a larger effective batch while keeping the per-step batch small. It does not make the GPU hold four batches in memory at once.

### Output 
If you run the code examples, you will notice:

- During the baseline run, the small language model has little knowledge of Golang programming. It may return a Python script or C/C++ code instead of Go code. 
- After fine-tuning, the small model has learned a little about Golang. It may not produce perfectly executable Go code, but it returns something that looks like a Go program. 
- We can improve the small language model's knowledge further by increasing the number of questions and training iterations. Twenty questions and 15 epochs are not much for a language model with millions of parameters. The more relevant data you provide, the more it can learn. 

---

## 4. What I Learned from the Experiments

A few practical lessons stood out:

- **Start small and verify early:** Check CUDA and test both models before starting a training run.
- **Save teacher responses:** Collecting API responses into JSONL means I can reuse the same dataset without repeatedly calling the remote teacher.
- **Watch your memory budget:** Quantization and LoRA help, but sequence length, batch size, activations, and other training settings also affect VRAM usage.
- **Understand what the loss tells you:** A decreasing CE loss means the student is fitting the training targets. It does not automatically mean the student will perform well on new prompts.
- **Test with fresh prompts:** My experiments use only 20 training prompts and a quick-sort test question. That may be fine for a small experiment, but not enough to establish general coding ability or reliable generalization.

---

## The Road Ahead

These experiments helped me understand how fine-tuning and knowledge distillation work in practice, even with limited hardware. There is still plenty to explore.

Some useful next steps would be:

- Try a larger and more varied Golang dataset.
- Evaluate the student on prompts that were not used during training.
- Compare different LoRA settings and training configurations.
- Explore word-level distillation using teacher token probabilities, where the teacher makes those probabilities available.

The last point is especially interesting because my current experiments use generated text, not teacher logits. That makes sequence-level distillation a practical starting point, while leaving soft-target distillation as a future experiment.

---

## Wrapping Up

You don't need an enterprise GPU to start learning about fine-tuning and knowledge distillation. A compact student model, a carefully chosen training dataset, and a clear experiment can teach you a lot.

If you're experimenting with small models too, give it a try and see what you can build!

Until next time, *Happy Experimenting!* 🧪
