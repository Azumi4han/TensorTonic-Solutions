This one is hard, since I don't know how to write cuda and how it works. 



So, why did we used "__shared__ float sdata[256]", what was the point of it?  



sdata is how threads **share their partial results** with each other. But do you mean by "how threads share their partial results" ? Before I answer, we need to understand what is the "block" in GPU world. 



Think about block as box that holds multiple threads. When we launch a kernel, we choose two numbers: `&lt;&lt;&lt;number of blocks, threads per block&gt;&gt;&gt;` All the blocks together form the **grid**. So `&lt;&lt;&lt;4, 256&gt;&gt;&gt;` means 4 blocks of 256 threads, for 1024 threads in total.

But it doesn't end here, they can share data between threads (NOT BLOCKS), which we call **"Shared memory"**, in the code we use "**__shared__**" puts that array in the block's shared memory, so all 256 threads in the block read and write the **same** array instead of each having a private copy. IN the code later we write `sdata[0];`  but it doesn't mean that we now assign 0 threads into shared memory, no, instead it now treats it as basic array index, so by writing `sdata[0];`  we get first element in the array. But what is the `__syncthreads()`** **? This barrier only waits for threads in the _same_ block, so we wait when all threads are arrived. Then they all continue together. Without syncing, we will get race condition, so it's important to add them. 

Okay, now we know what is "sdata". Now why we used "-INFINITY" ? Running max needs a starting point that is smaller than anything it will be compared with. Since `fmaxf(-INFINITY, x)` always returns x for any finite x, the first real element a thread sees simply replaces it. 

**But** **Why not 0?** If every input were negative, say [−5,−3,−8], starting at 0 would give m=0 instead of the true max −3. Starting at `-INFINITY` avoids that. Multiple libraries already handle -inf under the hood, but if you try to write in any language by your hand from scratch, you will run into a problem where: x &gt; 0, where "0" is a local max, therefore we will get "0" because there is no " [−5,−3,−8]" number that is more than 0, so using -inf is very good way to fix that bug. 



Good, now we know why we used "-INFINITY", now why didn't we used a "grid-stride loop" ? The one that we wrote in previous assignments: `for (int i = blockIdx.x  blockDim.x + threadIdx.x; i &lt; N; i += blockDim.x  gridDim.x)`, because the kernel launches one block per row, so a single block must cover the entire vector. A pure block-stride loop (threadIdx.x + stride blockDim.x) is sufficient; the full grid-stride form is unnecessary. So basically, we want to give calculation to one block, because one block can share memory, therefore we can use only block-stride loop, we of course can use the grid one, but we then will need to have if condition with `gridDim.x == 1`  so we will still end up using one block only.