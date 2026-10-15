#!/bin/bash
# Exit 0 if no process holds a Neuron device, else list the holders and exit 1.
holders=$(fuser -v /dev/neuron* 2>&1 | grep -v "USER\|kernel" | grep -v "^\s*$")
if [ -n "$holders" ]; then echo "NeuronCores busy:"; echo "$holders"; exit 1; fi
echo "NeuronCores free"
