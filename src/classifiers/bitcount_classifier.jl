"""
Bitcount (Hamming weight) classifier.

Classifies quantum states based on Hamming weight (number of 1s in binary).
Does not depend on qADV - pure Julia implementation.
"""


"""
    create_bitcount_classifier(n_classes) -> classifier_func

Create bit-count based classifier.

Classifies quantum states based on Hamming weight (number of 1s in binary):
    class_label = popcount(state) mod n_classes

# Arguments
- `n_classes`: Number of classes

# Returns
- classifier: Function mapping state_index (Int) -> class_label (Int)

# Examples
```julia
classifier = create_bitcount_classifier(5)
classifier(0b0000)  # 0 ones -> class 0
classifier(0b0011)  # 2 ones -> class 2
classifier(0b1111)  # 4 ones -> class 4
classifier(0b11111) # 5 ones % 5 -> class 0
```
"""
function create_bitcount_classifier(n_classes::Integer)
    function classifier(state_index::Integer)::Int
        bit_count = count_ones(state_index)
        return bit_count % n_classes
    end
    return classifier
end
