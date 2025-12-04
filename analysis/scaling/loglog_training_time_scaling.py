import numpy as np
import matplotlib.pyplot as plt
import os

# Data from user
system_sizes = np.array([22, 26, 32, 40, 44])
training_times = np.array([12.325194, 11.375862, 15.224052, 13.924972, 25.101043])

# Log-log plot
plt.figure(figsize=(7,5))
plt.loglog(system_sizes, training_times, 'o-', label='Measured data')

# Fit a line in log-log space
log_sizes = np.log(system_sizes)
log_times = np.log(training_times)
slope, intercept = np.polyfit(log_sizes, log_times, 1)
plt.loglog(system_sizes, np.exp(intercept) * system_sizes**slope, '--', label=f'Fit: O(n^{slope:.2f})')

plt.xlabel('System Size (n)')
plt.ylabel('Training Time (s)')
plt.title('Log-Log Plot: Training Time Scaling')
plt.legend()
plt.tight_layout()

# Save the plot
output_path = os.path.join(os.path.dirname(__file__), 'loglog_training_time_scaling.png')
plt.savefig(output_path, dpi=300)
plt.show()

print(f"Log-log fit exponent: {slope:.2f}") 