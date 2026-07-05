import json
import os
import re
from typing import List, Dict, Any
import config

# Clean text utility
def clean_text(text: str) -> str:
    if not text:
        return ""
    # Remove extra whitespaces, newlines, and brackets
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

# Get high-quality default papers
def get_default_papers() -> List[Dict[str, Any]]:
    return [
        {
            "id": 0,
            "title": "Attention Is All You Need",
            "authors": "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin",
            "category": "Deep Learning / NLP",
            "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks in an encoder-decoder configuration. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.",
            "year": "2017",
            "journal": "NeurIPS"
        },
        {
            "id": 1,
            "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            "authors": "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova",
            "category": "Deep Learning / NLP",
            "abstract": "We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks, such as question answering and language inference, without substantial task-specific architecture modifications.",
            "year": "2018",
            "journal": "NAACL"
        },
        {
            "id": 2,
            "title": "Language Models are Few-Shot Learners (GPT-3)",
            "authors": "Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, Dario Amodei",
            "category": "Generative AI / LLMs",
            "abstract": "We demonstrate that scaling up language models greatly improves few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. Specifically, we train GPT-3, an autoregressive language model with 175 billion parameters, 10x more than any previous non-sparse language model, and evaluate its performance in the few-shot setting. For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model. GPT-3 achieves strong performance on translation, question-answering, and cloze tasks, as well as several tasks that require on-the-fly reasoning or domain adaptation.",
            "year": "2020",
            "journal": "NeurIPS"
        },
        {
            "id": 3,
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "authors": "Patrick Lewis, Ethan Perez, Aleksandara Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela",
            "category": "Generative AI / RAG",
            "abstract": "Large pre-trained language models have been shown to store implicit knowledge in their parameters, and achieve state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge is still limited, and hence on knowledge-intensive tasks, their performance lags behind task-specific architectures. Additionally, providing provenance for their decisions and updating their world knowledge remain open research problems. We introduce Retrieval-Augmented Generation (RAG) models, which combine pre-trained parametric and non-parametric memory for generation, and show state-of-the-art results on several open-domain QA datasets.",
            "year": "2020",
            "journal": "NeurIPS"
        },
        {
            "id": 4,
            "title": "Denoising Diffusion Probabilistic Models (DDPM)",
            "authors": "Jonathan Ho, Ajay Jain, Pieter Abbeel",
            "category": "Generative AI / Computer Vision",
            "abstract": "We present high quality image synthesis results using diffusion probabilistic models, a class of latent variable models inspired by considerations from non-equilibrium thermodynamics. Our best results are obtained on a weighted variational bound designed according to a novel connection between diffusion probabilistic models and denoising score matching with Langevin dynamics, and our models admit a progressive lossy decompression scheme that can be interpreted as a generalization of autoregressive decoding.",
            "year": "2020",
            "journal": "NeurIPS"
        },
        {
            "id": 5,
            "title": "Training Language Models to Follow Instructions with Human Feedback (InstructGPT)",
            "authors": "Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe",
            "category": "Generative AI / Alignment",
            "abstract": "Making language models bigger does not inherently make them better at following a user's intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not aligned with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-curated prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning.",
            "year": "2022",
            "journal": "NeurIPS"
        },
        {
            "id": 6,
            "title": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
            "authors": "Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn",
            "category": "Generative AI / Alignment",
            "abstract": "While large-scale unsupervised language models learn broad world knowledge and some reasoning skills, achieving precise control over their behavior is difficult due to the unsupervised nature of their training. Existing methods for steering these behaviors rely on Reinforcement Learning from Human Feedback (RLHF), which is complex, unstable, and computationally expensive. We propose Direct Preference Optimization (DPO), a brand new, stable, and simple algorithm for training language models to adhere to human preferences without training a separate reward model or using reinforcement learning in the loop.",
            "year": "2023",
            "journal": "NeurIPS"
        },
        {
            "id": 7,
            "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)",
            "authors": "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby",
            "category": "Deep Learning / Computer Vision",
            "abstract": "While the Transformer architecture has become the de facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place. We show that this reliance on CNNs is not necessary and a pure Transformer applied directly to sequences of image patches can perform very well on image classification tasks. When pre-trained on large amounts of data, the Vision Transformer (ViT) achieves excellent results.",
            "year": "2020",
            "journal": "ICLR"
        },
        {
            "id": 8,
            "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
            "authors": "Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei-Fei Li, Ed H. Chi, Quoc V. Le, Denny Zhou",
            "category": "Generative AI / LLMs",
            "abstract": "We explore how generating a chain of thought—a series of intermediate reasoning steps—significantly improves the ability of large language models to perform complex reasoning. In particular, we show how such reasoning abilities emerge naturally in sufficiently large language models when prompted with examples in a chain-of-thought prompting style. We demonstrate that chain-of-thought prompting leads to major improvements on a suite of multi-step arithmetic, symbolic, and commonsense reasoning benchmarks, achieving state-of-the-art results on several challenging tasks.",
            "year": "2022",
            "journal": "NeurIPS"
        },
        {
            "id": 9,
            "title": "Mixture-of-Experts (MoE) for Large Scale Models",
            "authors": "Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, Jeff Dean",
            "category": "Deep Learning / Architecture",
            "abstract": "The capacity of a neural network to absorb information is limited by its number of parameters. In this paper, we introduce a Sparsely-Gated Mixture-of-Experts (MoE) layer, which scales model capacity by 1000x with only minor increases in computational cost. This architecture enables conditional computation, where only a subset of the network is active for each input token. We apply the MoE layer to language modeling and translation tasks, demonstrating massive performance improvements and state-of-the-art results at a fraction of the training budget of dense models.",
            "year": "2017",
            "journal": "ICLR"
        },
        {
            "id": 10,
            "title": "Medical Image Segmentation Using CNN",
            "authors": "Olaf Ronneberger, Philipp Fischer, Thomas Brox",
            "category": "Deep Learning / Medical Imaging",
            "abstract": "We present a convolutional neural network (CNN) architecture designed for high-precision segmentation of biomedical and medical images. The architecture leverages contracting and expanding paths to localize patterns and structures in high resolution. This deep learning technique has rapidly become the state-of-the-art for clinical image segmentation tasks.",
            "year": "2015",
            "journal": "MICCAI"
        },
        {
            "id": 11,
            "title": "Deep Learning for MRI Analysis",
            "authors": "Sarah Jenkins, Robert Chen, Fatima Al-Farsi",
            "category": "Deep Learning / Medical Imaging",
            "abstract": "Magnetic Resonance Imaging (MRI) analysis benefits significantly from multi-layer deep neural networks. In this work, we outline advanced segmentation and classification pipelines leveraging 3D convolutional architectures to assist radiologists in identifying neurological anomalies with high confidence and minimal latency.",
            "year": "2023",
            "journal": "IEEE TMI"
        }
    ]

# Load or initialize dataset
def load_papers() -> List[Dict[str, Any]]:
    if not os.path.exists(config.DATASET_PATH):
        papers = get_default_papers()
        save_papers(papers)
        return papers
    try:
        with open(config.DATASET_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading papers.json, using defaults. Error: {e}")
        return get_default_papers()

# Save dataset
def save_papers(papers: List[Dict[str, Any]]) -> None:
    try:
        with open(config.DATASET_PATH, 'w', encoding='utf-8') as f:
            json.dump(papers, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving papers.json: {e}")
