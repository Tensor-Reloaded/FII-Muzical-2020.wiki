## GAN 

A GAN, which stands for Generative Adversarial Network, is a relatively new machine learning architecture, proposed by Ian Goodfellow and his colleagues in 2014. At its core, it uses two neural networks – a generator and a discriminator – which are trained together through a zero-sum game: the generator has the objective of generating data that the discriminator classifies as “real” while the objective of the discriminator is to correctly identify what data is real and what is generated. 

Soon after their invention, many researchers saw the great potential of GANs, further studying them and bringing multiple improved variants which adress some of their initial shortcomings. Their real-world application also saw a rapid increase, some notable examples including: 

* image processing (generation of imaginary landscapes, humans, characters, paintings; photography inpainting)
* audio processing(sound generation, text-to-speech synthesis, voice conversion) 
* video generation and prediction 
* 3D model generation from images
* creation of synthetic healthcare data 
* approximations and data generations in physics experiments etc.

#### Projects using GANs to generate instrumental music and/or vocals:

1. MuseGAN (https://github.com/salu133445/musegan, https://arxiv.org/abs/1709.06298)

    * project on music generation which generates polyphonic music of multiple instruments (music generated from scratch or accompanying a given track)
    * bars as the basic compositional unit, multiple-track piano-roll representation
    * proposes three models: jamming model (multiple independent generators creating music of its own track, each with separate discriminators); composer model (a single generator creating a multi-channel piano-roll, with one discriminator); hybrid model (combines the two other models)
    * two methods to model the temporal structure: generation from scratch (generates fixed-length musical phrases by viewing bar progression as another dimension to grow the generator) and track-conditional generation (the bar sequence of a specific track is given by hand and tries to learn the temporal structure of that track to generate the remaining tracks)
    * datasets: a piano-roll dataset derived from the Lakh MIDI dataset (over 176 000 unique MIDI files) and a subset derived from LMD-matched (over 45 000 MIDIs matched to entries in the Million Song Dataset)
    * metrics for evaluation: EB (ratio of empty bars), UPC (number of used pitch classes per bar), QN (ratio of “qualified” notes), DP (ratio of notes in 8 or 16 beat patterns) and TD (tonal distance)
    * a listening test with 144 subjects was conducted, every subject had to listen to nine music clips in random order and rate them in terms of whether they had pleasant harmony, had unified rhythm, had a clear musical structure, were coherent + an overall rating in a 5-point Likert scale
    * the results show that the hybrid model is preferred by pros and non-pros for generation from scratch and by pros for conditional generation, while the jamming model is preferred by non-pros for conditional generation; they also suggest that the composer and the hybrid models perform better at handling inter-track interdependency

2. WGANSing (https://github.com/MTG/WGANSing, https://arxiv.org/abs/1903.10729)
    * a multi-voice singing voice synthesizer inspired by the DCGAN (Deep Convolutions Generative Adversarial Networks) architecture and optimized using the Wasserstein-GAN algorithm
    * uses a block-wise generative model for singing voice synthesis, which allows for modelling temporal dependencies among features, much like the inter-pixel dependencies are modelled by the GAN architecture in image generation; only the timbre is modelled     
    * Wasserstein-GAN was chosen over the regular GAN to solve issues like vanishing gradient, mode collapse and instability; it optimizes an efficient approximation of the Earth-Mover (EM) distance between the generated and the real distributions
    * for the generator, an encoder-decoder schema was used; both the encoder and the decoder consist of 5 convolutional layers with filter size 3; the connections between their corresponding layers follow the U-Net architecture
    * the input conditioning of the system consists of frame-wise phoneme annotations, represented as a one-hot vector and continuous fundamental frequency extracted by the spectral autocorrelation algorithm; additionally, the system is conditioned on the singer identity as a one-hot vector broadcast throughout the time dimension
    * the WORLD vocoder was used for the acoustic modelling of the singing voice
    * the used dataset was the NUS-48E corpus, consisting of 48 popular English songs, sung by 12 male and female singers, leading to a total of 169 minutes of recordings with over 
    * 25 000 phoneme annotations
    * for objective evaluation, the Mel-Cepstral Distortion metric was used, while for subjective evaluation, an online AB test with participants being asked to choose between two presented examples of phrases from the songs; also in the evaluation, the system is compared to the NPSS (Neural Parametric Singing Synthesiser, a deep learning based singing voice synthesis method) trained on the same dataset, to the re-synthesis of the original songs using the WORLD vocoder and also to samples of WGANSing with different singers 
    * the results show that the proposed model is qualitatively competitive with regards to both the original baseline and the NPSS 

#### Other similar projects using GAN:
GANSynth, WaveGAN, MuseGAN, MidiNet

#### Tools for working with GANs
* https://poloclub.github.io/ganlab/ - interactive visualization tool to learn and experiment with Generative Adversarial Networks (GANs)
* https://github.com/hannesdm/gan-tools - repository containing the boilerplate code necessary to train Generative Adversarial Networks in the standard, non-saturating framework and in the Wasserstein framework
* https://github.com/tensorflow/gan - tooling for GANs in TensorFlow
* https://torchgan.readthedocs.io/en/latest/ - package providing an easy to use API for training popular GANs as well as develop newer variants
* https://github.com/kwotsin/mimicry - PyTorch GAN library that reproduces research results for popular GANs 

#### Other useful GAN related links:

* https://en.wikipedia.org/wiki/Generative_adversarial_network
* https://papers.nips.cc/paper/5423-generative-adversarial-nets.pdf
* https://www.frontiersin.org/articles/10.3389/fpubh.2020.00164/full
* https://www.mathworks.com/help/deeplearning/ug/train-generative-adversarial-network.html
* https://github.com/nightrome/really-awesome-gan - applications of GANs
* https://machinelearningmastery.com/impressive-applications-of-generative-adversarial-networks/
* https://www.manning.com/books/gans-in-action

## GPT(will be used for generating lyrics)

#### As a small description using Q&A:

1. What is a GPT and its purpose?
    * A GPT(Generative Pre-Training) is an gigantic Artificial Intelligence neural network model that is based on deep learning, which has as purpose mostly generating text as similar with a human as possible	
2. How does a GPT work?
    * The GPT is trained in a semi-supervised approach using an Natural Language Processing for text study(labeling and text classification). Following this step of training there is the Unsupervised pre-training
    * Unsupervised pre-training is a special case of semi-supervised learning where the goal is to find a good initialization point instead of modifying the supervised learning objective.
3. How are we going to use this?
    * We are most probably going to use an already implemented GPT architecture from Open AI since building it from scratch will actually lower the quality of the results, from both logic and data perspective.
        * Shorter described as: we will configure an already existing GPT infrastructure such as OpenAI GPT

#### Related articles and resources:

1. Article defining GPT, its architecture, usage and behaviour:
    * https://s3-us-west-2.amazonaws.com/openai-assets/research-covers/language-unsupervised/language_understanding_paper.pdf
2. Future usage reference, Open AI GPT: 
    * https://huggingface.co/transformers/model_doc/gpt.html
3. Already existent lyrics generators:
    * https://theselyricsdonotexist.com/
    * https://boredhumans.com/lyrics_generator.php


## Datasets

There are available various collections of music datasets, each one having its own advantages and disadvantages. For Music Generation a music dataset should contain free access for audio files, open source encoding, lyrics, musical genre classification and vocals.

Possible data sets with pros and cons:
1. FMA: A Dataset For Music Analysis
    * https://github.com/mdeff/fma
    * 917 GiB and 343 days of Creative Commons-licensed audio from 106,574 tracks from 16,341 artists and 14,854 albums
    * MP3 format for audio files
    * Provides a hierarchical taxonomy of 161 genres
    * No lyrics available
2. NSynth
    * https://magenta.tensorflow.org/datasets/nsynth
    * High-quality dataset of annotated musical notes
    * Contains 305,979 musical notes, each with a unique pitch, timbre, and envelope
    * Open source audio encoding
    * Classification for instruments
    * No vocals, lyrics or songs, only samples of musical notes
3. Million Song Dataset
    * http://millionsongdataset.com/
    * Most popular dataset
    * Audio files are not available for free
    * The entire dataset has 280 GiB
    * Contains audio analysis, lyrics and genre classification
4. The Lakh MIDI Dataset
    * https://colinraffel.com/projects/lmd/
    * 176,581 unique MIDI files, 45,129 of which have been matched and aligned to entries in the Million Song Dataset

## Application architecture

One essential operation that is found in a neural network is the multiplication of matrices, and we know it is an expensive operation. The solution is running the multiplication algorithm using more threads to parallelize the process. Because GPU have much more threads than CPU we can run each operation in parallel, each thread performing a single operation.

Possible solutions for training using a GPU

#### Cloud with free license:
1. Google Colab 

#### Cloud based on trial credit:
1. Google Clouds
    * $300 free credit
    * https://cloud.google.com/free
2. AWS
    * $100 free credit.
    * https://education.github.com/pack?sort=popularity&tag=Cloud
3. Microsoft Azure cloud
    * $100 free credit.
    * https://education.github.com/pack?sort=popularity&tag=Cloud
	
#### Our hardware with GPU:
1. Laptops
    * discrete GPU
2. Nvidia Jetson Nano
	
#### Frameworks working with GPU
1. Tensorflow
    * compatible with nvidia cards
    * https://www.tensorflow.org/install/gpu
2. PyTorch
    * compatible with nvidia cards
    * https://pytorch.org/docs/stable/cuda.html

#### Conclusion:
For the development of the project we can use google colab with PyTorch , but for training we will use one of the cloud solutions or personal hardware.


