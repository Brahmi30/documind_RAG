from src.retrieve import retrieve

questions = [

    # 1. Paraphrased on-topic (PDF contains the answers)
    "Why is blockchain considered a secure and immutable way of storing transaction records?",
    "Explain how Proof of Work helps nodes agree on valid transactions.",
    "In what ways does decentralization differ from centralization in blockchain?",

    # 2. Vague on-topic (PDF contains relevant information)
    "How does this technology actually work?",
    "What are the different ways participants reach an agreement?",
    "How is data kept safe in this system?",

    # 3. Subject-related but not covered in sufficient detail
    "Explain the complete process of writing and deploying smart contracts using Solidity.",
    "How do zero-knowledge proofs work in blockchain networks?",
    "How can artificial intelligence be integrated with blockchain technology?",

    # 4. Related but absent from the PDFs
    "What is blockchain sharding, and how does it improve scalability?",
    "Explain how Layer 2 solutions reduce blockchain transaction fees.",
    "How does cross-chain interoperability allow different blockchain networks to communicate?",

    # 5. Completely unrelated questions
    "What is the capital of France?",
    "Explain how photosynthesis works in plants.",
    "Who invented the telephone?"
]
for q in questions:
    r = retrieve(q, k=1)[0]
    print(f"{r['distance']:.3f}  p.{r['page']}  {q}")