import sys
sys.path.append('/Users/nickcataldo/Downloads/DGPO-DGPO_dev-8')

import torch
import numpy as np
import gymnasium as gym
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor
from onpolicy.config import get_config
import matplotlib.pyplot as plt
from collections import defaultdict

def load_trained_actor(model_path):
    """Load the trained actor network"""
    
    parser = get_config()
    all_args = parser.parse_known_args([
        '--env_name', 'mujoco',
        '--scenario_name', 'Walker2d-v4',
        '--algorithm_name', 'ours',
        '--max_z', '10',
        '--hidden_size', '64',
        '--use_recurrent_policy',
        '--num_agents', '1'
    ])[0]
    
    all_args.use_recurrent_policy = True
    
    # Walker2d-v4 has 17-dimensional observations
    obs_shape = [27]  # 17 (Walker obs) + 10 (z-vector) = 27
    # Walker2d-v4 has 6-dimensional actions
    action_space = gym.spaces.Box(low=-1, high=1, shape=(6,))
    
    actor = R_Actor(all_args, obs_shape, action_space, device='cpu')
    actor.load_state_dict(torch.load(model_path, map_location='cpu'))
    actor.eval()
    
    print("✓ Actor network loaded and ready!")
    return actor

def run_episode(actor, strategy_z, max_steps=1000, render=True, verbose=True):
    """Run one episode with the trained agent"""
    
    env = gym.make('Walker2d-v4', render_mode='human' if render else None)
    obs, info = env.reset()
    
    # Add z-vector
    z_vec = np.zeros(10)
    z_vec[strategy_z] = 1.0
    obs_with_z = np.concatenate([z_vec, obs])
    
    # Initialize RNN state
    rnn_state = np.zeros((1, 64))
    mask = np.ones((1, 1))
    
    episode_reward = 0
    done = False
    step = 0
    
    # Track trajectory for analysis
    rewards_per_step = []
    
    if verbose:
        print(f"🎮 Running Strategy {strategy_z}...")
    
    while not done and step < max_steps:
        obs_tensor = torch.FloatTensor(obs_with_z).unsqueeze(0)
        rnn_state_tensor = torch.FloatTensor(rnn_state)
        mask_tensor = torch.FloatTensor(mask)
        
        with torch.no_grad():
            action, _, rnn_state_new = actor(obs_tensor, rnn_state_tensor, mask_tensor, deterministic=True)
        
        action_np = action.cpu().numpy()[0]
        rnn_state = rnn_state_new.cpu().numpy()
        
        obs, reward, terminated, truncated, info = env.step(action_np)
        done = terminated or truncated
        
        obs_with_z = np.concatenate([z_vec, obs])
        
        episode_reward += reward
        rewards_per_step.append(reward)
        step += 1
    
    env.close()
    
    if verbose:
        print(f"✓ Episode finished: Reward = {episode_reward:.2f}, Steps = {step}")
    
    return episode_reward, step, rewards_per_step

def test_all_strategies(actor, num_episodes=3, max_steps=1000, render=True):
    """Test all 10 strategies"""
    
    print("\n" + "="*80)
    print("🔬 COMPREHENSIVE STRATEGY ANALYSIS - Walker2d-v4")
    print("="*80)
    print(f"Testing ALL 10 strategies with {num_episodes} episodes each")
    print(f"Max steps per episode: {max_steps}")
    print("="*80 + "\n")
    
    all_results = {}
    
    for z in range(10):  # Test all 10 strategies
        print(f"\n{'='*80}")
        print(f"🎯 Strategy {z}/9")
        print(f"{'='*80}")
        
        rewards = []
        steps_taken = []
        
        for ep in range(num_episodes):
            print(f"Episode {ep+1}/{num_episodes}...", end=" ")
            reward, steps, _ = run_episode(actor, strategy_z=z, max_steps=max_steps, render=render, verbose=False)
            rewards.append(reward)
            steps_taken.append(steps)
            print(f"Reward: {reward:.2f}, Steps: {steps}")
        
        avg_reward = np.mean(rewards)
        std_reward = np.std(rewards)
        avg_steps = np.mean(steps_taken)
        best_reward = np.max(rewards)
        worst_reward = np.min(rewards)
        
        all_results[z] = {
            'avg_reward': avg_reward,
            'std_reward': std_reward,
            'avg_steps': avg_steps,
            'best_reward': best_reward,
            'worst_reward': worst_reward,
            'all_rewards': rewards
        }
        
        print(f"\n📊 Strategy {z} Summary:")
        print(f"   Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
        print(f"   Best/Worst: {best_reward:.2f} / {worst_reward:.2f}")
        print(f"   Average Steps: {avg_steps:.1f}")
    
    return all_results

def plot_strategy_comparison(results):
    """Create visualization comparing all strategies"""
    
    print("\n" + "="*80)
    print("📊 Generating Comparison Plots...")
    print("="*80)
    
    strategies = list(results.keys())
    avg_rewards = [results[z]['avg_reward'] for z in strategies]
    std_rewards = [results[z]['std_reward'] for z in strategies]
    best_rewards = [results[z]['best_reward'] for z in strategies]
    worst_rewards = [results[z]['worst_reward'] for z in strategies]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('DGPO Strategy Diversity Analysis - Walker2d-v4', fontsize=16, fontweight='bold')
    
    # Plot 1: Average rewards with error bars
    ax1 = axes[0, 0]
    ax1.bar(strategies, avg_rewards, yerr=std_rewards, capsize=5, alpha=0.7, color='steelblue')
    ax1.set_xlabel('Strategy (z value)', fontsize=12)
    ax1.set_ylabel('Average Reward', fontsize=12)
    ax1.set_title('Average Reward per Strategy', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=np.mean(avg_rewards), color='r', linestyle='--', label=f'Overall Mean: {np.mean(avg_rewards):.2f}')
    ax1.legend()
    
    # Plot 2: Best vs Worst performance
    ax2 = axes[0, 1]
    width = 0.35
    x = np.arange(len(strategies))
    ax2.bar(x - width/2, best_rewards, width, label='Best', alpha=0.7, color='green')
    ax2.bar(x + width/2, worst_rewards, width, label='Worst', alpha=0.7, color='red')
    ax2.set_xlabel('Strategy (z value)', fontsize=12)
    ax2.set_ylabel('Reward', fontsize=12)
    ax2.set_title('Best vs Worst Performance', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(strategies)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Reward distribution (box plot)
    ax3 = axes[1, 0]
    all_rewards_list = [results[z]['all_rewards'] for z in strategies]
    bp = ax3.boxplot(all_rewards_list, labels=strategies, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax3.set_xlabel('Strategy (z value)', fontsize=12)
    ax3.set_ylabel('Reward Distribution', fontsize=12)
    ax3.set_title('Reward Variability Across Strategies', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Strategy ranking
    ax4 = axes[1, 1]
    sorted_strategies = sorted(strategies, key=lambda z: results[z]['avg_reward'], reverse=True)
    sorted_rewards = [results[z]['avg_reward'] for z in sorted_strategies]
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_strategies)))
    ax4.barh(range(len(sorted_strategies)), sorted_rewards, color=colors)
    ax4.set_yticks(range(len(sorted_strategies)))
    ax4.set_yticklabels([f'Strategy {z}' for z in sorted_strategies])
    ax4.set_xlabel('Average Reward', fontsize=12)
    ax4.set_title('Strategy Ranking (Best to Worst)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('dgpo_walker_strategy_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Plot saved as 'dgpo_walker_strategy_comparison.png'")
    plt.show()

def print_detailed_summary(results):
    """Print comprehensive summary statistics"""
    
    print("\n" + "="*80)
    print("📈 DETAILED SUMMARY - ALL 10 STRATEGIES (Walker2d-v4)")
    print("="*80)
    
    # Overall statistics
    all_avg_rewards = [results[z]['avg_reward'] for z in range(10)]
    overall_mean = np.mean(all_avg_rewards)
    overall_std = np.std(all_avg_rewards)
    
    print(f"\n🌟 Overall Performance:")
    print(f"   Mean across all strategies: {overall_mean:.2f} ± {overall_std:.2f}")
    print(f"   Best strategy: Strategy {np.argmax(all_avg_rewards)} ({np.max(all_avg_rewards):.2f})")
    print(f"   Worst strategy: Strategy {np.argmin(all_avg_rewards)} ({np.min(all_avg_rewards):.2f})")
    print(f"   Performance range: {np.max(all_avg_rewards) - np.min(all_avg_rewards):.2f}")
    
    # Diversity metric
    diversity = overall_std
    print(f"\n🎨 Diversity Analysis:")
    print(f"   Strategy diversity (std): {diversity:.2f}")
    if diversity > 100.0:
        print(f"   ✓ HIGH diversity - strategies are significantly different!")
    elif diversity > 50.0:
        print(f"   ✓ MODERATE diversity - strategies show some variation")
    else:
        print(f"   ⚠ LOW diversity - strategies are similar")
    
    # Individual strategy details
    print(f"\n📋 Individual Strategy Details:")
    print(f"{'Strategy':<12} {'Avg Reward':<15} {'Best':<10} {'Worst':<10} {'Std':<10}")
    print("-" * 80)
    for z in range(10):
        print(f"Strategy {z:<3} {results[z]['avg_reward']:>8.2f}        "
              f"{results[z]['best_reward']:>8.2f}  {results[z]['worst_reward']:>8.2f}  "
              f"{results[z]['std_reward']:>8.2f}")
    
    print("="*80)

def main():
    print("="*80)
    print("🤖 DGPO COMPREHENSIVE STRATEGY ANALYSIS - Walker2d-v4")
    print("="*80)
    
    # Load trained model
    model_path = './onpolicy/scripts/results/mujoco/Walker2d-v4/ours/Mujoco_Walker_test/wandb/latest-run/files/actor.pt'
    
    print(f"\n📁 Loading model from: {model_path}")
    actor = load_trained_actor(model_path)
    
    # Test all strategies
    results = test_all_strategies(
        actor, 
        num_episodes=3,      # 3 episodes per strategy
        max_steps=1000,      # Walker episodes are longer than Reacher
        render=False         # Set to True to see visualization (slower)
    )
    
    # Print detailed summary
    print_detailed_summary(results)
    
    # Create comparison plots
    plot_strategy_comparison(results)
    
    print("\n✅ Analysis complete!")
    print("="*80)

if __name__ == "__main__":
    main()
