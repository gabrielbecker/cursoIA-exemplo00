import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    // Criamos um modelo sequencial, que é uma pilha linear de camadas
    const model = tf.sequential();

    // Primeira camada da rede:
    // entrada de 7 posições (idade normalizada + 3 cores + 3 localizações)

    // 80 neuronios = aqui coloquei tudo isso, pq tem pouca base de treino
    // quanto mais neuronios, mais complexa a rede pode aprender
    // e conseguentemente, mais processamento ela vai usar

    // A ReLU age como um filtro
    // É como se ela deixasse somente os dados interessantes seguirem viagem na rede
    // Se a informação chegou nesse neuronio é positiva, passa para frente
    // se for zero ou negativo, pode jogar fora, não vai servir para nada
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }));

    // Saida: 3 neuronios, um para cada categoria (premium, medium, basic)
    // activation softmax: normaliza a saide em probabilidades
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

    // Compilamos o modelo com otimizador Adam (Adaptive Moment Estimation)
    // é um treinador pessoal moderno para redes neurais
    // ajusta os pesos da rede de forma eficiente e inteligente
    // aprender com o histórico de erros e acertos, para melhorar o processo de treinamento
    // loss: categoricalCrossentropy ele compara o que o modelo "acha" (os scores de cada categoria) 
    // com o que é a resposta correta (o label one-hot encoded)
    // quanto mais distante da previsão do modelo da resposta correte, maior o erro (loss) 
    // e o modelo vai ajustar os pesos para tentar diminuir esse erro
    // Exemplo classico: classificação de imagens, recomendação e categorização de usuário
    // qualquer coisa em que a resposta certa é 'apenas uma entre várias categorias possíveis
    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    // Treinamos o modelo por 100 épocas
    await model.fit(
        inputXs,
        outputYs,
        {
            verbose: 0, // Mostra o progresso do treinamento
            epochs: 100, // quantidade de vezes que o modelo vai passar por todo o dataset de treino
            shuffle: true, // Embaralha os dados a cada época para melhorar o aprendizado
            callbacks: {
                // onEpochEnd: (epoch, logs) => {
                //     console.log(`Epoch ${epoch}: loss = ${logs.loss}`);
                // }
            }
        }
    );

    return model;
}


async function predict(model, pessoa) {
    // transformar o array js para o tensor (tfjs)
    const tfInput = tf.tensor2d([pessoa]);

    // Faz a predição (output será um vetor de 3 probabilidades)
    const pred = model.predict(tfInput);
    const predArray = await pred.array()
    
    return predArray[0].map((prob, index) => ({prob, index}));

}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

// quanto mais dado melhor
// assis o algoritmo consegue entender melhor os padrões complexos
const model = await trainModel(inputXs, outputYs)

const pessoa = {nome: 'zé', idade: 28, cor: 'verde', localizacao: 'Curitiba'}
// Normalizamos os dados da nova pessoa usoando o mesmo padrão do treino
// Exenmplo idade_min = 25, idade_max = 40, então (28 - 25) / (40 - 25) = 0.2

const pessoaTensorNormalizado = [
    0.2, // idade normalizada
    1, // azul
    0, // vermelho
    0, // verde
    0, // São Paulo
    1, // Rio
    0  // Curitiba
]

const predictions = await predict(model, pessoaTensorNormalizado)
const results = predictions
    .sort((a,b) => b.prob - a.prob)
    .map(p => `${labelsNomes[p.index]} (${(p.prob * 100).toFixed(2)}%)`)
    .join('\n');

console.log(results)