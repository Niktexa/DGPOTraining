import matplotlib.pyplot as plt
import numpy as np

# Your data
users = [100, 200, 300, 400, 500, 600, 700]
times = [473, 1161, 2657, 4716, 7988, 9838, 12577]

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(users, times, 'bo-', linewidth=2, markersize=8, label='Actual Data')

# Add linear and quadratic reference lines for comparison
linear_fit = [u * (473/100) for u in users]  # Linear scaling: time proportional to users
quadratic_fit = [(u/100)**2 * 473 for u in users]
plt.plot(users, linear_fit, 'g--', linewidth=2, alpha=0.7, label='Linear (O(n))')
plt.plot(users, quadratic_fit, 'r--', linewidth=2, alpha=0.7, label='Quadratic (O(n²))')

plt.xlabel('Number of Users')
plt.ylabel('Execution Time (seconds)')
plt.title('WiFi Simulation Scalability: Execution Time vs Network Size')
plt.grid(True, alpha=0.3)
plt.legend()

# Add data point labels
for i, (x, y) in enumerate(zip(users, times)):
    plt.annotate(f'{y}s', (x, y), textcoords="offset points", xytext=(0,10), ha='center')

plt.tight_layout()
plt.show()

# Print scaling analysis
print("Scaling Analysis:")
print("Users\tTime(s)\tScaling Factor")
for i, (u, t) in enumerate(zip(users, times)):
    factor = t / times[0] if i > 0 else 1.0
    print(f"{u}\t{t}\t{factor:.2f}x")