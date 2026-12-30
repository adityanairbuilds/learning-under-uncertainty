# Learning Under Uncertainty

A C++ simulation comparing how different algorithms make decisions when they don't know which option gives the best reward.

There are four options (arms), each with a different probability of returning a reward of 1 instead of 0. The algorithms start without knowing these probabilities and learn from the rewards they actually receive.

The project compares random selection, epsilon-greedy (10% random exploration), upper confidence bound (UCB), and Thompson sampling with a Beta(1,1) prior. Each algorithm runs for 2,000 rounds and the experiment is repeated 200 times. In one scenario the probabilities stay fixed at 15%, 35%, 55%, and 75%. In the other, they change to 80%, 35%, 55%, and 15% after round 1,000.

## Results

When the rewards stayed fixed, Thompson sampling performed best, with a mean cumulative expected regret of 18.12 compared to 72.19 for epsilon-greedy and 79.98 for UCB.

When the rewards changed, UCB performed best, with a mean cumulative expected regret of 81.76 compared to 286.24 for Thompson sampling and 518.08 for epsilon-greedy. UCB chose the new best option in about 84.2% of the first 250 rounds after the change. Thompson sampling chose it only 3.6% of that time, although it recovered later.

Regret measures how much expected reward is lost by choosing an option other than the best available one. Lower regret is better.

![Learning curves](results/learning.png)

![Cumulative regret](results/regret.png)

Each point in the learning curves shows the best-arm selection rate over 50 rounds, averaged across all trials. The dashed line marks the change in reward probabilities.

## Technologies

C++ - simulation and decision-making algorithms

Python - analysis and visualization

CSV - experimental results

## Running the project

Install a C++17 compiler and Python 3.10 or later. From the project folder, run:

```sh
g++ -std=c++17 -O2 simulation.cpp -o simulation
./simulation
python3 -m pip install -r requirements.txt
python3 analyze.py
python3 -m unittest test_results
```

The results folder contains the individual runs, summary statistics and graphs. The reference run used GCC 14.2 and fixed random seeds. Different C++ standard libraries can produce slightly different random samples.

## Limitations

This uses simulated binary rewards, not real human or economic data. The algorithms keep their entire history and are not told when the probabilities change. Only one change in probabilities and one set of algorithm parameters are tested. The results do not show that UCB is always better in changing environments or that these algorithms model human decision-making.
