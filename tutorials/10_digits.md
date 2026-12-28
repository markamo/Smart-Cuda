# 10. A network that reads digits

You draw a digit with the mouse, and a neural network says which one it is. While you draw, you see what every layer of the network finds.

![A drawn 3, what each layer finds, and the answer](../docs/digits.png)

```
./build/digitsExample
```
The complete program is [examples/digits.cu](../examples/digits.cu). You need lessons 1, 2 and 4. You do not need to know anything about neural networks.

## What is a neural network?
A chain of simple calculations with many numbers in them, the **weights**. Nobody chooses the weights. A training program shows the network thousands of examples, and changes the weights a little after each mistake.

So there are two programs:

1. **Training**, in Python with PyTorch: [digits_train.py](../examples/digits_train.py). It needs 55 000 handwritten digits and writes the weights to a file.
2. **Answering**, in Smart CUDA. It only uses the weights. That is this lesson.

You do not need to train it yourself: the weights are in the repository.

## The plan
Each layer is a stage of a pipeline, and each has a shape of its own:

| Stage | Shape of its output | What it does |
|---|---|---|
| `center` | 28 x 28 | makes the drawing look like the examples of the training |
| `lines` | 28 x 28 x 8 | looks for 8 small patterns, everywhere |
| `lines, smaller` | 14 x 14 x 8 | keeps the largest of 2 x 2 |
| `shapes` | 14 x 14 x 16 | looks for 16 patterns made of the 8 before |
| `shapes, smaller` | 7 x 7 x 16 | keeps the largest of 2 x 2 |
| `points` | 10 | adds up what speaks for each digit |
| `chances` | 10 | turns the points into chances that add up to 1 |

In code, the shape is the second argument, and 0 means "the same as the layer before":
```C++
p.add("lines", {28, 28, 8}, findPatterns, w.first, w.firstBias_);
p.add("lines, smaller", {14, 14, 0}, shrink);
p.add("shapes", {14, 14, 16}, findPatterns, w.second, w.secondBias_);
p.add("shapes, smaller", {7, 7, 0}, shrink);
p.add("points", {10, 1, 1}, addUp, w.answer, w.answerBias_);
p.add("chances", chances);
```
The kernel runs once for each element of its **output**. So a kernel asks: "I am one number of the result. Which numbers do I need?"

## Looking for a pattern
A pattern is 5 x 5 weights. Lay it on the picture, multiply each weight with the pixel under it, and add everything up. The sum is large where the picture looks like the pattern. This is called a convolution:
```C++
float sum = bias[feature];
for (smartSize c = 0; c < in.sizeZ(); c++)          // all layers of the input
	for (int j = 0; j < 5; j++)
		for (int i = 0; i < 5; i++)
		{
			const smartSize px = x + i - 2, py = y + j - 2;
			if (px >= 0 && py >= 0 && px < in.sizeX() && py < in.sizeY()) sum += weights(i, j, c, feature) * in(px, py, c);
		}
out(x, y, feature) = sum > 0 ? sum : 0;
```
* The weights are a 4D array: `x`, `y`, layer of the input, and pattern.
* The last line removes what is negative: "not found" is 0. Without it, the whole network could be replaced by one single layer.

## Keeping the largest
`shrink` keeps the largest of 2 x 2 values. The picture gets smaller, and it matters less where exactly something was found. After that, the same 5 x 5 pattern covers twice as much of the drawing.

## The answer
`addUp` has 784 weights for each digit, one for each number of the last layer. Everything that speaks for a 3 makes the points of the 3 larger. `chances` turns ten numbers of any size into ten numbers from 0 to 1.

## Weights from PyTorch
PyTorch writes the shape as `(patterns, layers, y, x)`, and there the **last** direction is the fastest. In Smart CUDA it is the **first**: `(x, y, layers, patterns)`. So the numbers are in the same order in memory, and copying is enough:
```C++
first = smartOwn<float>(5, 5, 1, 8);
first = firstWeights;
```

## The step that is easy to forget
A program like this can be perfect with the test data, and still fail with your drawing. The training digits are all 20 x 20 pixels large, with their weight in the middle. A small 7 in the corner is something that the network has never seen.

So the first stage finds the ink, moves its middle to the center, and resizes it. **Data must be prepared in the same way for training and for use.** In the window you see the result under "Centered".

How much does it matter? We drew 500 sloppy digits by program, in different sizes and places. With centering, 98.8 % were read correctly. When the paper was only shrunk, it was 75.4 %.

A mouse also draws other lines than a pen. That is why the training turns, stretches and thickens its digits at random.

## Is it right?
Two checks:
```
./build/digitsExample check
./build/digitsExample check t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
```
* The first one draws all ten digits with lines, and the network must read each of them.
* The second one reads the 10 000 test digits of MNIST, which were not used for training. The answer is 99.16 %, the same 9916 digits out of 10 000 that PyTorch counts, on the GPU and on the CPU.

`digits_train.py folder` downloads these files.

## What it cannot do
* **It always answers with a digit.** Draw a house, and it says "0, 100 % sure". A cross is a 4, also with 100 %. The number only compares the ten digits with each other. It does not know "none of them".
* **It cannot learn here.** Training needs every calculation backwards too. PyTorch does that well.
* **It is not made for speed.** Each number is calculated in the simplest way, one picture at a time. For large networks, use a library such as TensorRT.

What Smart CUDA is good for here is looking inside, and your own steps before and after a network.

## Try it
1. Draw a 7 with and without a line through the middle. Which shapes change?
2. Draw a 4 and slowly turn it into a 9. When does the answer change?
3. Remove the stage `center`, and shrink the paper with a simple average. Then draw something small in a corner.
4. Show the pipeline itself: `window.show(p)`. The arrow keys go through the layers.
