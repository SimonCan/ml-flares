'''
Plot the training results.
'''

import numpy as np
import matplotlib.pylab as plt
from matplotlib.ticker import MaxNLocator

# Read the per epoch data.
data = np.loadtxt('results/training.log', usecols=[2, 6, 10, 14, 17, 20, 27, 30, 33])

# Prepare the plot.
width = 10
height = 8
plt.rc('text', usetex=True)
plt.rc('font', family='arial')
plt.rc("figure.subplot", left=0.18)
plt.rc("figure.subplot", right=.95)
plt.rc("figure.subplot", bottom=.15)
plt.rc("figure.subplot", top=.92)
fig = plt.figure(figsize=(width, height))
ax = fig.add_subplot(111)

# Plot the data.
plt.plot(data[:, 0], data[:, 1], label=r'$\mathrm{Training\ Loss}$', linestyle='-', linewidth=2)
plt.plot(data[:, 0], data[:, 2], label=r'$\mathrm{Validation\ Loss}$', linestyle='--', linewidth=2)
plt.plot(data[:, 0], data[:, 6], label=r'$\mathrm{Precision}$', linestyle='-.', linewidth=2)
plt.plot(data[:, 0], data[:, 7], label=r'$\mathrm{Recall}$', linestyle=':', linewidth=2)
plt.plot(data[:, 0], data[:, 8], label=r'$\mathrm{F1\ Score}$', linestyle='-', linewidth=4)

# Make plot pretty.
plt.tick_params(axis='both', which='major', length=8, labelsize=20)
plt.tick_params(axis='both', which='minor', length=4, labelsize=20)
plt.xlabel(r'$\mathrm{Epoch}$', fontsize=25)
plt.ylabel(r'$\mathrm{Value}$', fontsize=25)
plt.title(r'$\mathrm{Training\ Results}$', fontsize=30)
plt.xlim(xmin=0, xmax=19)
plt.ylim(ymin=0)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))

# legend
plt.legend(loc=0, shadow=False, fancybox=False, numpoints=1)
leg = plt.gca().get_legend()
# Change the font size of the legend.
ltext = leg.get_texts() # all the text.Text instance in the legend
for i in range(len(ltext)):
    legLine = ltext[i]
    legLine.set_fontsize(25)
    legLine.set_family('serif')
frame = leg.get_frame()
frame.set_facecolor('1.0')
leg.draw_frame(False)

plt.gca().yaxis.get_offset_text().set_fontsize(24)

for tick in ax.yaxis.get_major_ticks():
    tick.label1.set_fontname('serif')
for tick in ax.xaxis.get_major_ticks():
    tick.label1.set_fontname('serif')

for label in ax.xaxis.get_ticklabels():
    label.set_position((0, -0.03))
for label in ax.yaxis.get_ticklabels():
    label.set_position((-0.03, 0))

# Save the plot.
plt.savefig('fig/training_results.pdf')
plt.savefig('fig/training_results.png')