# Final Project Report — Group 20: AI Racer

**Group Members:**
* B114020011 Yu-Cheng Chang (張宇承)
* B114020019 Shih-Chuan Tung (董世詮)
* B114020030 Yu-Hsiang Lo (羅榆翔)

**Problem:**
To satisfy curiosity and train an AI agent to drive a race car using deep learning techniques.

**Solution:**
`accapi` from GitHub, ResNet-18 fine-tuning, and Deep Reinforcement Learning (Soft Actor-Critic).

**Surprising Findings:**
During Reinforcement Learning experiments, we discovered that simpler reward functions yielded significantly better results. Specifically, rewarding the agent solely based on speed outperformed more complex reward formulations that factored in track completion progress, distance traveled, or deviation from the track center.

---

## A. Introduction

### a. Motivation
One of our group members recently started sim racing and hit a plateau in improving lap times. Therefore, we initiated this project to explore whether deep learning could be used to train an AI driver that could serve as a benchmark and learning reference.

### b. Purpose
The goal of this project is to train an artificial intelligence model within the racing simulator *Assetto Corsa Competizione* (ACC) to challenge fastest lap records by learning track characteristics and vehicle telemetry parameters. The system integrates Deep Reinforcement Learning (specifically Soft Actor-Critic, SAC) and supervised computer vision models to achieve real-time computation and decision-making.

### c. Background
*Assetto Corsa Competizione* (ACC) is a highly realistic racing simulator focused primarily on GT3 championships, with additional DLC support for GT2 and GT4 cars. Renowned for its high fidelity and detailed physics engine, ACC is widely regarded as a premier sim-racing title and serves as the official platform for several FIA-sanctioned esports competitions. Consequently, we selected ACC as our simulation environment and utilized sim-racing hardware to collect training data for our autonomous driving models.

Compared to ACC (released in 2018), its predecessor *Assetto Corsa* (AC, released in 2013) has garnered sustained attention in academia and the modding community due to its maturity, stability, and high mod compatibility. Numerous academic studies have explored autonomous driving training and benchmarking in AC, providing valuable references for our work.

However, our literature review revealed significant challenges in applying Reinforcement Learning (RL) within this simulation environment. Many studies note that even after running thousands of episodes, an RL agent is not guaranteed to complete a single full lap. Even on relatively simple tracks, model performance often remains unstable, highlighting the difficulty of training robust autonomous racing agents—which further motivated our investigation.

### d. Approach
1. **Supervised Fine-Tuning:** We utilized transfer learning by loading pre-trained weights into a **ResNet-18** architecture, unfreezing the fourth residual block (`layer4`) and the fully connected (`fc`) layer for fine-tuning.
2. **Multimodal Dataset Construction:** Beyond standard classroom approaches, we paired gameplay video frames with synchronized CSV telemetry records, indexing each frame with corresponding vehicle telemetry data.
3. **Reinforcement Learning:** Inspired by related academic literature, we also implemented a Deep Reinforcement Learning agent using the Soft Actor-Critic (SAC) algorithm, evaluating its performance based on speed, track completion progress, and alignment with the racing line.
4. **Real-Time Inference Pipeline:** For validation, we built a real-time screen capture and telemetry pipeline that feeds live inputs into the trained model to generate steering, throttle, and brake commands. Due to time constraints, while the inference pipeline and model outputs were successfully implemented, full closed-loop vehicle control within the live game remains a work in progress.

### e. Novelty
To the best of our knowledge, we are among the first to attempt this type of autonomous driving implementation in *Assetto Corsa Competizione* (ACC), as virtually all publicly available research and open-source repositories focus on the original *Assetto Corsa* (AC). Unlike most AC studies that rely exclusively on Reinforcement Learning, we combined supervised computer vision (trained on human simulator driving footage and telemetry) with virtual controller output, while simultaneously exploring hyperparameter adjustments in RL to encourage exploration and reduce the number of episodes required to complete a lap.

---

## B. Details of the Approach

### a. Supervised Learning Model (ResNet-18 Fine-Tuning)

#### i. Local Development Environment Setup
Setting up the environment presented immediate challenges. Installing PyTorch (both release and preview builds) initially threw errors because PyTorch only supported up to Python 3.12 at the time, whereas Python 3.13 was installed on our system. We had to uninstall Python, revert to version 3.12, reconfigure environment variables, and install the NVIDIA CUDA Toolkit to enable GPU-accelerated training.

#### ii. Exporting In-Game Telemetry Data
We needed two types of game data: complete lap logs for offline model training, and live telemetry for real-time inference.
* **Offline Lap Logs:** Using *Telemetry v14.2 with JRE*, complete lap telemetry (including track timing and vehicle states) was automatically exported as CSV files upon completing each lap.
* **Real-Time Data (`accapi`):** We integrated the open-source `accapi` repository from GitHub to extract live game data such as track conditions, car coordinates ($X, Y, Z$), speed, and gear.
* **Challenges with Shared Memory / UDP:** We spent two weeks attempting to extract additional real-time physics data (steering angle, RPM, throttle, and brake inputs). ACC outputs data via two interfaces: *Broadcast* (used by `accapi`) and *Shared Memory*. While we successfully captured raw binary physical packets over UDP using tools like `ACC ShmemUDP Relay` and `acbc`, decoding the raw binary packet structure proved intractable within our timeframe. Thus, we proceeded using the telemetry variables accessible via `accapi`.

#### iii. Real-Time Screen Capture Pipeline
To minimize latency during inference, we eliminated intermediate disk I/O (such as saving PNG files) and processed captured frames directly in memory:
1. **Frame Preprocessing:** Captured frames are converted to RGB format via `Pillow`, resized to $224 \times 224$ pixels, and normalized to match the ResNet-18 input specifications.
2. **Visual Verification:** An OpenCV preview window (`Captured Frame`) was implemented to verify in real time that the screen capture region aligned accurately with the game window.
3. **Multithreading Architecture:** To prevent blocking operations from bottlenecking frame rates, screen capture and model inference were decoupled into separate threads communicating via a thread-safe `queue.Queue` buffer.

#### iv. Data Collection
Training data was collected manually using a sim-racing setup (force-feedback steering wheel, direct-drive wheelbase, and pedals) on the **Monza** circuit in ACC:
* **Recorded Runs:** We recorded three datasets consisting of 1 lap, 7 laps, and 8 laps (16 laps total). Recording just the initial clean 1-lap test dataset took roughly an hour, and over 200 practice laps were driven to collect the multi-lap datasets.
* **Video Specifications:** Screen recordings were captured at $1280 \times 720$ resolution at $30\text{ FPS}$ starting from a rolling start across the finish line, with all non-essential HUD/UI elements hidden to prevent visual distractions.
* **Dataset Repository:** [Google Drive Link](https://drive.google.com/drive/folders/1OnmUpyRRNM-aPDnKXyWVv3K05eHI7lsd?usp=sharing)

#### v. Data Preprocessing
1. **Video Preprocessing:** Videos were downsampled to $160 \times 120$ resolution at $20\text{ FPS}$ in grayscale and normalized to reduce computational overhead.
2. **CSV Preprocessing:** Irrelevant telemetry columns were pruned to retain core features.
3. **Frame-Telemetry Alignment:** A typical lap (~1 minute 50 seconds) yielded approximately $2,200$ video frames and over $7,000$ telemetry rows. Telemetry rows were proportionally mapped as labels onto corresponding video frames to construct paired `(frame_tensor, telemetry_label)` samples.

#### vi. Model Architecture & Temporal Splitting
* **Inputs & Outputs:** The fine-tuned ResNet-18 takes the processed video frame tensor alongside vehicle speed and track $(X, Y)$ coordinates, outputting predicted **steering angle**, **throttle percentage**, and **brake percentage**.
* **Block-Shuffled Train/Test Split (80% / 20%):** Standard random splitting destroys temporal dependencies inherent in driving data, while sequential splitting on a single lap leaves 20% of the track unseen during training. To balance temporal continuity with randomness, we implemented a custom `create_shuffled_indices` function that partitions the dataset into fixed-length contiguous sub-sequences and shuffles the order of those blocks. This preserves local sequential dynamics while preventing sequence-memorization overfitting.

#### vii. Model Execution
Live telemetry from `accapi` (defaulting to zeros during offline testing) and desktop frames captured via Windows API (`win32gui`, `win32ui`) are converted into PyTorch tensors and passed into the model inside a `torch.no_grad()` inference loop to output real-time control predictions (`Steering`, `Throttle`, `Brake`).

---

### b. Reinforcement Learning (Soft Actor-Critic, SAC)

Inspired by Reference [b], we implemented a Deep Reinforcement Learning setup using the **Soft Actor-Critic (SAC)** algorithm to explore autonomous driving in *Assetto Corsa*.

#### i. Data Collection & Observation Space
An in-game Python application communicates via local sockets with an external standalone Python training script. The Policy Network (Actor) receives an observation vector comprising:
* Track completion progress ($\rho$) and previous step progress ($\rho_{t-1}$)
* Vehicle speed ($V_t$) and velocity vector
* World coordinates $(X, Y, Z)$
* Lap count and invalid-lap flag (triggered when more than two wheels leave the track)
* Heading angle error and lateral distance deviation from the track centerline

The Actor outputs continuous actions for **throttle**, **brake**, and **steering angle**.

#### ii. Reward Shaping
We evaluated five distinct reward functions ($R_1$ through $R_5$):
1. **Speed ($R_1$):**
   $$R_1 = \frac{V_t}{V_{\max}}$$
   Rewards the agent proportionally to its current speed relative to maximum speed.
2. **Speed and Track Progress ($R_2$):**
   $$R_2 = \frac{V_t}{V_{\max}} + \rho_t$$
   Combines speed with overall track completion progress.
3. **Delta Progress ($R_3$):**
   $$R_3 = \Delta \rho_t = \rho_t - \rho_{t-1}$$
   Rewards incremental forward progress at each timestep rather than raw speed.
4. **Speed and Delta Progress ($R_4$):**
   $$R_4 = \frac{V_t}{V_{\max}} + \Delta \rho_t$$
   Balances high velocity with consistent forward progression.
5. **Speed with Heading & Centerline Deviation Penalties ($R_5$):**
   Penalizes directional misalignment and lateral offset from the track centerline alongside speed, prioritizing driving stability.

#### iii. In-Game Environment Setup
* **Track & Mode:** Practice mode on **Silverstone 1967** (selected for its relatively simple layout), spawning directly on the starting line.
* **Vehicle:** **Ferrari 458 GT2** with default tires and automatic transmission enabled so the agent can focus on steering and longitudinal control.
* **Conditions:** 0 AI opponents, *Ideal Conditions* enabled, track-limit *Penalties* active, and frame rate locked at **$30\text{ FPS}$** to standardize step intervals.
* **Virtual Controller:** Configured as a virtual gamepad with tuned `speed sensitivity`, `steering speed`, `steering gamma`, and `steering filter`.

#### iv. System Architecture
* **In-Game Assetto Corsa App:** Listens for game state updates, streams telemetry over local sockets, and resets the car to the starting line upon detecting a virtual `F10` keypress at the end of each episode.
* **Standalone Training App:** Implements the SAC architecture (Haarnoja et al., 2018), consisting of a squashed Gaussian MLP **Actor** ($\pi_\phi$) and two MLP **Critic** Q-networks ($Q_{\theta_1}, Q_{\theta_2}$), each with two hidden layers of 256 ReLU units, paired with an experience replay buffer and virtual joystick driver.

---

## C. Results

### a. Real-Time Screen Inference (Supervised Model)
The real-time screen capture and OpenCV monitoring pipeline successfully streamed desktop frames into the fine-tuned ResNet-18 model, producing continuous predictions for `Steering`, `Throttle`, and `Brake` in the terminal.

### b. Reinforcement Learning Experiments
Training was initialized with the following SAC hyperparameters:
* `gamma`: $0.99$, `polyak`: $0.995$, `lr`: $1 \times 10^{-3}$, `alpha`: $0.02$
* `batch_size`: $100$, `n_episodes`: $10,000$, `replay_size`: $10^6$
* `start_steps`: $10,000$, `update_after`: $10,000$, `update_every`: $50$

Across all five reward functions, off-track excursions and excessively slow progress incurred penalties, while passing track checkpoints granted bonuses. Due to computational and time constraints (as literature indicates even $10,000$ episodes may not suffice for a full lap), each configuration was trained for a limited number of episodes. The peak performance metrics are summarized below:

| Reward Function | Highest Episode Avg Speed (`EpAvgSpeed High`) | Max Track Distance (`Dist High (%)`) | Training Video |
| :--- | :---: | :---: | :--- |
| **$R_1$:** Speed | **61.13** | **27.93%** | [YouTube](https://youtu.be/QV016BXqWxI) |
| **$R_2$:** Speed + Progress | 36.58 | 14.99% | [YouTube](https://youtu.be/puR33zZ12nc) |
| **$R_3$:** Delta Progress | 34.56 | 12.90% | [YouTube](https://youtu.be/M3uI-oXLAlc) |
| **$R_4$:** Speed + Delta Progress | 11.68 | 5.60% | — |
| **$R_5$:** Speed + Centerline/Angle Error | 5.04 | 2.19% | — |

**Key Observations:**
* **$R_1$ Outperformed Composite Rewards:** The pure speed reward ($R_1$) achieved both the highest average speed ($61.13$) and the farthest track completion ($27.93\%$), aided in part by the straightaway immediately following the starting line.
* **Local Optima in $R_5$:** Under $R_5$, the agent frequently stalled at a fixed spot shortly after the starting line. Because moving forward risked incurring centerline/angle penalties and lowering average speed, the agent learned a conservative local optimum of remaining stationary to avoid negative rewards. Adjusting hyperparameters to emphasize short-term returns and faster policy updates helped encourage forward exploration.

---

## D. Discussion and Conclusions

This project explored the application of deep learning and reinforcement learning to autonomous racing in *Assetto Corsa Competizione* and *Assetto Corsa*. While we successfully built end-to-end data pipelines, fine-tuned visual-telemetry models, and trained SAC agents, several key insights and areas for future improvement emerged:

1. **Balancing Temporal Continuity and Randomness:** Driving data is inherently sequential. Our block-shuffling strategy (`create_shuffled_indices`) effectively preserved local temporal structure while preventing overfitting. Future iterations could expand dataset diversity across multiple tracks, weather conditions, and car setups, and incorporate explicit recurrent architectures such as **LSTM** or **GRU** to better capture long-term temporal dependencies.
2. **Reward Design and Generalization in RL:** None of the five reward formulations completed a full lap within our training budget, indicating substantial room for refining reward shaping and extending training duration across multiple circuits to improve generalization. Notably, simpler reward signals (such as $R_1$) proved far more effective at driving initial exploration than heavily penalized composite rewards.
3. **Engineering Reflections:** Developing real-time screen capture, telemetry parsing, and virtual controller pipelines from scratch was both challenging and rewarding. Although time constraints prevented full closed-loop deployment in live ACC races despite having functional model outputs, this project laid a strong technical foundation for future work toward a fully autonomous sim-racing agent.

---

## E. Statement of Individual Contribution

* **Yu-Cheng Chang (張宇承) — 33.33%:** Reinforcement Learning research and training (`ACRL`), literature review, model design, experimental evaluation, and written report.
* **Shih-Chuan Tung (董世詮) — 33.33%:** Team leadership, project ideation, supervised model architecture, simulator data collection (driver), video and telemetry preprocessing, real-time telemetry extraction and integration, literature review, and written report.
* **Yu-Hsiang Lo (羅榆翔) — 33.33%:** Real-time screen capture pipeline, connecting live video feeds to model inference, literature review, model design, experimental evaluation, and written report.

---

## F. References

1. Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. arXiv:1801.01290 [cs.LG].
2. Ruiter, J. de (2024). *Developing Effective Autonomous Driving for Sim Racing through Reinforcement Learning in Assetto Corsa*.
3. Remonda, A., Hansen, N., Raji, A., Musiu, N., Bertogna, M., Veas, E. E., & Wang, X. (2024). *A simulation benchmark for autonomous racing with large-scale human data*. arXiv.
4. Telemetry v14.2 with JRE: https://www.overtake.gg/threads/telemetry-tool-for-acc.187592/
5. GitHub - `accapi`: https://github.com/EmperorCookie/accapi