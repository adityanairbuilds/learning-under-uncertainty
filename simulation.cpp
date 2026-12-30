#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace std;

const int arms = 4;
const int steps = 2000;
const int trials = 200;
const int change = 1000;
const int window = 50;
const int tail = 250;
const double epsilon = 0.1;

const array<double, arms> before = {0.15, 0.35, 0.55, 0.75};
const array<double, arms> after = {0.80, 0.35, 0.55, 0.15};
const array<string, 4> names = {"Random", "Epsilon-greedy", "UCB", "Thompson"};

struct Agent {
    array<int, arms> pulls{};
    array<int, arms> wins{};

    int choose(int method, mt19937& rng) const {
        uniform_int_distribution<int> arm(0, arms - 1);
        uniform_real_distribution<double> uniform(0, 1);
        if (method == 0 || (method == 1 && uniform(rng) < epsilon))
            return arm(rng);

        array<double, arms> score{};
        int total = 0;
        for (int n : pulls) total += n;

        for (int i = 0; i < arms; i++) {
            if (method == 3) {
                // A Beta(a,b) sample is X/(X+Y), with independent gamma samples.
                gamma_distribution<double> success(wins[i] + 1, 1);
                gamma_distribution<double> failure(pulls[i] - wins[i] + 1, 1);
                double x = success(rng);
                double y = failure(rng);
                score[i] = x / (x + y);
            } else {
                if (pulls[i] == 0) return i;
                score[i] = double(wins[i]) / pulls[i];
                if (method == 2)
                    score[i] += sqrt(2 * log(total) / pulls[i]);
            }
        }

        // Break exact ties randomly rather than favoring the first arm.
        vector<int> best;
        double maximum = *max_element(score.begin(), score.end());
        for (int i = 0; i < arms; i++)
            if (score[i] == maximum) best.push_back(i);
        uniform_int_distribution<int> tie(0, int(best.size()) - 1);
        return best[tie(rng)];
    }

    void update(int arm, int reward) {
        pulls[arm]++;
        wins[arm] += reward;
    }
};

struct Block {
    double regret = 0;
    int best_picks = 0;
};

int main() {
    filesystem::create_directories("results");
    ofstream runs("results/runs.csv");
    ofstream curves("results/curves.csv");
    if (!runs || !curves) {
        cerr << "Could not open output files.\n";
        return 1;
    }
    runs.precision(12);
    curves.precision(12);
    runs << "scenario,algorithm,trial,reward,first_half_regret,second_half_regret,total_regret,early_second_best,final_best\n";
    curves << "scenario,algorithm,start,end,best_choice_rate,cumulative_regret\n";

    for (string scenario : {"stationary", "switching"}) {
        array<array<Block, steps / window>, 4> blocks{};

        for (int trial = 0; trial < trials; trial++) {
            mt19937 environment(1000 + trial);
            uniform_real_distribution<double> uniform(0, 1);
            vector<array<double, arms>> draws(steps);
            // Every algorithm sees the same potential rewards for a given trial.
            // Each agent only observes the reward for the arm it actually chose.
            for (auto& row : draws)
                for (double& u : row) u = uniform(environment);

            for (int method = 0; method < 4; method++) {
                mt19937 rng(50000 + 4 * trial + method);
                Agent agent;
                double first_regret = 0, second_regret = 0;
                int reward_sum = 0, early_best = 0, final_best = 0;

                for (int t = 0; t < steps; t++) {
                    const auto& p = (scenario == "switching" && t >= change)
                                    ? after : before;
                    int best = int(max_element(p.begin(), p.end()) - p.begin());
                    int choice = agent.choose(method, rng);
                    int reward = draws[t][choice] < p[choice];
                    agent.update(choice, reward);
                    reward_sum += reward;

                    // Expected regret is the gap in reward probabilities, not
                    // the difference between two random observed rewards.
                    double gap = p[best] - p[choice];
                    if (t < change) first_regret += gap;
                    else second_regret += gap;

                    if (t >= change && t < change + tail)
                        early_best += choice == best;
                    if (t >= steps - tail) final_best += choice == best;

                    auto& block = blocks[method][t / window];
                    block.regret += gap;
                    block.best_picks += choice == best;
                }

                runs << scenario << ',' << names[method] << ',' << trial + 1
                     << ',' << reward_sum << ',' << first_regret << ',' << second_regret
                     << ',' << first_regret + second_regret
                     << ',' << double(early_best) / tail << ',' << double(final_best) / tail
                     << '\n';
            }
        }

        for (int method = 0; method < 4; method++) {
            double cumulative = 0;
            for (int b = 0; b < steps / window; b++) {
                const auto& block = blocks[method][b];
                cumulative += block.regret / trials;
                curves << scenario << ',' << names[method] << ',' << b * window + 1
                       << ',' << (b + 1) * window << ','
                       << double(block.best_picks) / (trials * window) << ','
                       << cumulative << '\n';
            }
        }
    }

    cout << "Saved results from " << trials << " trials per algorithm and scenario.\n";
}
