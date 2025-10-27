"""
Quick visualization script to see the environments in action!
This will open windows showing MountainCar and Acrobot.
"""

import gymnasium as gym
import time

def visualize_environment(env_name, episodes=2, max_steps=500):
    """
    Visualize an environment with rendering enabled.
    """
    print(f"\n{'='*60}")
    print(f"VISUALIZING: {env_name}")
    print(f"{'='*60}")
    print("A window will open showing the environment.")
    print("Press Ctrl+C to stop early if needed.\n")
    
    env = gym.make(env_name, render_mode="human")
    
    for episode in range(episodes):
        print(f"Episode {episode + 1}/{episodes}")
        observation, info = env.reset()
        
        for step in range(max_steps):
            # Random policy for visualization
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            
            time.sleep(0.02)  # Slow down to watch
            
            if terminated or truncated:
                print(f"  Episode ended at step {step + 1}")
                time.sleep(1)  # Pause between episodes
                break
    
    env.close()
    print(f"Finished visualizing {env_name}\n")

if __name__ == "__main__":
    print("="*60)
    print("ENVIRONMENT VISUALIZATION")
    print("="*60)
    print("\nThis script will show you both environments in action!")
    print("Watch how they behave with random actions.\n")
    
    # Visualize MountainCar
    visualize_environment("MountainCar-v0", episodes=2, max_steps=200)
    
    # Visualize Acrobot
    visualize_environment("Acrobot-v1", episodes=2, max_steps=500)
    
    print("="*60)
    print("VISUALIZATION COMPLETE!")
    print("="*60)