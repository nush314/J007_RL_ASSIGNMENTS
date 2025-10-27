"""
Gymnasium Assignment - Environment Testing and Analysis
Author: Student
Date: October 27, 2025

This script tests two Gymnasium environments and provides detailed analysis:
1. MountainCar-v0
2. Acrobot-v1
"""

import gymnasium as gym
import numpy as np
import time


def analyze_environment(env_name, num_episodes=5, max_steps=1000, render=False):
    """
    Analyze a Gymnasium environment by running multiple episodes and collecting statistics.
    
    Args:
        env_name: Name of the environment
        num_episodes: Number of episodes to run
        max_steps: Maximum steps per episode
        render: Whether to render the environment
    
    Returns:
        Dictionary containing analysis results
    """
    print(f"\n{'='*70}")
    print(f"ANALYZING ENVIRONMENT: {env_name}")
    print(f"{'='*70}\n")
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make(env_name, render_mode=render_mode)
    
    # Get environment information
    print("ENVIRONMENT SPECIFICATIONS:")
    print("-" * 70)
    print(f"Observation Space: {env.observation_space}")
    print(f"Action Space: {env.action_space}")
    
    # Detailed space analysis
    if hasattr(env.observation_space, 'shape'):
        print(f"\nObservation Details:")
        print(f"  - Shape: {env.observation_space.shape}")
        if hasattr(env.observation_space, 'low') and hasattr(env.observation_space, 'high'):
            print(f"  - Low bounds: {env.observation_space.low}")
            print(f"  - High bounds: {env.observation_space.high}")
    
    if hasattr(env.action_space, 'n'):
        print(f"\nAction Details:")
        print(f"  - Number of discrete actions: {env.action_space.n}")
    elif hasattr(env.action_space, 'shape'):
        print(f"\nAction Details:")
        print(f"  - Continuous action shape: {env.action_space.shape}")
        if hasattr(env.action_space, 'low') and hasattr(env.action_space, 'high'):
            print(f"  - Low bounds: {env.action_space.low}")
            print(f"  - High bounds: {env.action_space.high}")
    
    # Run episodes and collect statistics
    print(f"\n\nRUNNING {num_episodes} EPISODES:")
    print("-" * 70)
    
    episode_lengths = []
    episode_rewards = []
    success_count = 0
    observation_samples = []
    
    for episode in range(num_episodes):
        observation, info = env.reset(seed=42 + episode)
        episode_reward = 0
        step_count = 0
        
        # Store first observation of each episode
        observation_samples.append(observation.copy() if hasattr(observation, 'copy') else observation)
        
        for step in range(max_steps):
            # Simple random policy for demonstration
            action = env.action_space.sample()
            
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1
            
            if render:
                time.sleep(0.01)
            
            if terminated or truncated:
                if terminated:
                    success_count += 1
                break
        
        episode_lengths.append(step_count)
        episode_rewards.append(episode_reward)
        
        print(f"Episode {episode + 1}: Steps={step_count}, Reward={episode_reward:.2f}, "
              f"Ended={'Success' if terminated else 'Truncated'}")
    
    env.close()
    
    # Calculate statistics
    avg_length = np.mean(episode_lengths)
    std_length = np.std(episode_lengths)
    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    success_rate = (success_count / num_episodes) * 100
    
    print(f"\n\nSTATISTICS SUMMARY:")
    print("-" * 70)
    print(f"Average Episode Length: {avg_length:.2f} ± {std_length:.2f} steps")
    print(f"Average Episode Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"Min/Max Episode Length: {min(episode_lengths)} / {max(episode_lengths)}")
    print(f"Min/Max Episode Reward: {min(episode_rewards):.2f} / {max(episode_rewards):.2f}")
    
    # Sample observations
    print(f"\n\nSAMPLE OBSERVATIONS (First 3 episodes):")
    print("-" * 70)
    for i, obs in enumerate(observation_samples[:3]):
        print(f"Episode {i+1} initial state: {obs}")
    
    return {
        'env_name': env_name,
        'observation_space': str(env.observation_space),
        'action_space': str(env.action_space),
        'avg_length': avg_length,
        'std_length': std_length,
        'avg_reward': avg_reward,
        'std_reward': std_reward,
        'success_rate': success_rate,
        'episode_lengths': episode_lengths,
        'episode_rewards': episode_rewards
    }


def provide_environment_analysis(env_name):
    """
    Provide detailed written analysis for the environment.
    """
    print(f"\n\n{'='*70}")
    print(f"DETAILED ANALYSIS: {env_name}")
    print(f"{'='*70}\n")
    
    if env_name == "MountainCar-v0":
        print("OBSERVATION SPACE:")
        print("  The observation is a 2D vector containing:")
        print("  - Position: ranges from -1.2 to 0.6")
        print("    (car's horizontal position, goal is at 0.5)")
        print("  - Velocity: ranges from -0.07 to 0.07")
        print("    (car's speed and direction)")
        print()
        
        print("ACTION SPACE:")
        print("  Discrete actions with 3 options:")
        print("  - 0: Accelerate left (push car to the left)")
        print("  - 1: Don't accelerate (no push)")
        print("  - 2: Accelerate right (push car to the right)")
        print()
        
        print("GOAL/OBJECTIVE:")
        print("  Get the underpowered car to the top of the right hill.")
        print("  The car's engine is not strong enough to climb the hill in a single pass.")
        print("  Success: Reach position >= 0.5 (the flag at the top)")
        print("  The car must learn to build momentum by rocking back and forth.")
        print()
        
        print("EPISODE DURATION:")
        print("  - Maximum steps: 200 (unless modified)")
        print("  - With random policy: Usually hits max steps (200)")
        print("  - With trained agent: Can solve in 100-150 steps")
        print("  - Episode ends when: goal reached OR max steps exceeded")
        print()
        
        print("WHAT MAKES IT CHALLENGING:")
        print("  1. Sparse Rewards: -1 reward per step, 0 only at goal")
        print("     - No intermediate feedback for getting closer")
        print("     - Hard to learn which actions are helpful")
        print()
        print("  2. Counter-intuitive Strategy: Must go LEFT first to gain momentum")
        print("     - Going directly right doesn't work")
        print("     - Requires building up speed by swinging back and forth")
        print()
        print("  3. Long-term Planning: Actions have delayed consequences")
        print("     - Building momentum takes many steps")
        print("     - Need to learn a sequence of actions, not just single actions")
        print()
        print("  4. Exploration Problem: Random actions rarely succeed")
        print("     - Success rate with random policy: ~0%")
        print("     - Agent must discover the rocking strategy through exploration")
        
    elif env_name == "Acrobot-v1":
        print("OBSERVATION SPACE:")
        print("  The observation is a 6D vector containing:")
        print("  - cos(theta1): Cosine of angle of first joint")
        print("  - sin(theta1): Sine of angle of first joint")
        print("  - cos(theta2): Cosine of angle of second joint")
        print("  - sin(theta2): Sine of angle of second joint")
        print("  - Angular velocity of first joint (thetadot1)")
        print("  - Angular velocity of second joint (thetadot2)")
        print()
        print("  Using sin/cos instead of raw angles avoids discontinuity at ±π")
        print("  and provides better learning signal for neural networks.")
        print()
        
        print("ACTION SPACE:")
        print("  Discrete actions with 3 options:")
        print("  - 0: Apply -1 torque to the joint between links")
        print("  - 1: Apply 0 torque (no action)")
        print("  - 2: Apply +1 torque to the joint between links")
        print()
        
        print("GOAL/OBJECTIVE:")
        print("  Swing the two-link pendulum (acrobot) upward to reach a target height.")
        print("  The acrobot starts hanging downward (both links pointing down).")
        print("  Success: Raise the tip of the second link above a threshold height")
        print("  The system is underactuated - only the joint between links has actuation,")
        print("  not the base. Must use swing-up dynamics to build momentum.")
        print()
        
        print("REWARD STRUCTURE:")
        print("  - Reward: -1 for every timestep before reaching the goal")
        print("  - Goal reached: 0 reward (episode terminates)")
        print("  - Total reward: Negative number equal to steps taken")
        print("  - Better performance = fewer steps = less negative reward")
        print()
        
        print("EPISODE DURATION:")
        print("  - Maximum steps: 500 (default)")
        print("  - With random policy: Usually 200-500 steps (often fails)")
        print("  - With trained agent: Can solve in 100-200 steps")
        print("  - Episode ends when: goal reached OR max steps exceeded")
        print()
        
        print("WHAT MAKES IT CHALLENGING:")
        print("  1. Underactuated System: Only middle joint is controlled")
        print("     - Cannot directly control the base joint")
        print("     - Must exploit dynamic coupling between links")
        print("     - Requires understanding of swing-up control")
        print()
        print("  2. Nonlinear Dynamics: Complex physics interactions")
        print("     - Gravity, centrifugal, and Coriolis forces")
        print("     - Small changes in action cause large state changes")
        print("     - Sensitive to initial conditions and timing")
        print()
        print("  3. Sparse Rewards: Constant -1 until goal reached")
        print("     - No feedback on progress toward goal")
        print("     - Difficult to learn which actions help")
        print("     - Similar to MountainCar's reward structure")
        print()
        print("  4. High-Dimensional State: 6D continuous observation")
        print("     - More complex than MountainCar (2D)")
        print("     - Trigonometric encoding (sin/cos) adds complexity")
        print("     - Requires learning angular dynamics")
        print()
        print("  5. Momentum Building: Must swing back and forth")
        print("     - Similar to MountainCar, requires rhythmic motion")
        print("     - Must pump energy into system gradually")
        print("     - Random actions typically fail to reach goal")


def main():
    """
    Main function to run the assignment tasks.
    """
    print("="*70)
    print("GYMNASIUM ASSIGNMENT - ENVIRONMENT TESTING AND ANALYSIS")
    print("="*70)
    print("\nThis script will test and analyze two Gymnasium environments:")
    print("1. MountainCar-v0")
    print("2. Acrobot-v1")
    print("\nNote: Set render=True in analyze_environment() to see visualizations")
    print("="*70)
    
    # Task 1 & 2: Test and analyze environments
    
    # Environment 1: MountainCar-v0
    results_mountaincar = analyze_environment(
        env_name="MountainCar-v0",
        num_episodes=5,
        max_steps=200,
        render=False  # Set to True to see visualization
    )
    
    provide_environment_analysis("MountainCar-v0")
    
    # Environment 2: Acrobot-v1
    results_acrobot = analyze_environment(
        env_name="Acrobot-v1",
        num_episodes=5,
        max_steps=500,
        render=False  # Set to True to see visualization
    )
    
    provide_environment_analysis("Acrobot-v1")
    
    # Summary comparison
    print(f"\n\n{'='*70}")
    print("COMPARATIVE SUMMARY")
    print(f"{'='*70}\n")
    
    print("MountainCar-v0:")
    print(f"  - Observation Space: 2D (position, velocity)")
    print(f"  - Action Space: 3 discrete actions")
    print(f"  - Average Episode Length: {results_mountaincar['avg_length']:.1f} steps")
    print(f"  - Average Reward: {results_mountaincar['avg_reward']:.1f}")
    print(f"  - Difficulty: Sparse rewards, requires momentum building")
    
    print("\nAcrobot-v1:")
    print(f"  - Observation Space: 6D (angles and angular velocities)")
    print(f"  - Action Space: 3 discrete actions")
    print(f"  - Average Episode Length: {results_acrobot['avg_length']:.1f} steps")
    print(f"  - Average Reward: {results_acrobot['avg_reward']:.1f}")
    print(f"  - Difficulty: Underactuated control, nonlinear dynamics")
    
    print("\n" + "="*70)
    print("ASSIGNMENT COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()