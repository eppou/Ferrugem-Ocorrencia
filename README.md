# Model Bundle / Projeto Ferrugem

## Observaçoes
Projeto teve duas frentes, uma tocada pelo Cristiano Kemmer, que organizou o banco do Consórcio, o tratamento inicial dos dados e a implementação do baseline do Beruski , além da versão inicial usando ML.
A segunda foi tocada pelo Marcos Pretti; os dados foram serializados temporalmente (o termo augmentation é utilizado no source), e então foram desenvolvidos os modelos de ML, incluindo o híbrido.
O repositório foi se tornando muito grande e com muitas funções e os dados inicialmente usados de precipitação estavam incorretos. Por conta disso, foi tudo movido para o banco no servidor do CIA-Agro, e existem Dags para acesso aos dados de precipitação criadas pelo João Ferraz. As instâncias podem ser acessadas e requisitadas via API a partir da própria URL do site do consórcio.

A partir desse ponto, o modelo ficará salvo num repositório à parte do Marcos Vinicius Pretti (eppou no github https://github.com/eppou/ASR-TimeNet) e a versão feita para o app mapas ficará no repositório  do Eduardo https://github.com/EduardoCTWN/PredicaoFerrugem.
A partir daqui, deixo o repositório como fonte histórica.

## Executar o projeto
1. Instalar o [Poetry](https://python-poetry.org)
2. Executar `poetry install` na raiz do projeto
3. Executar `poetry shell` para entrar no ambiente virtual configurado no Poetry
4. Criar arquivo config.cfg, caso for usar o banco de ocorrencias colocar endereço e porta seguindo o exemplo.
5. Rodar o projeto com `python main.py <parametro>`, onde `<parametro>` é alguma das opções no método `match_and_run()` em `main.py`.

Para rodar a pipeline padrão do projeto: `python main.py pipeline`.

## Resultados
Os resultados são gerados pelo parâmetro `pipeline_results` ou `pipeline` para pasta `output/`. Após gerados, os resultados
devem ser carregados na pasta do Jupyter com o parâmetro `output_load_jupyter`.

Após carregados, entrar na pasta `notebook/` (fora do shell do Poetry) e executar `pip install` e em seguida `jupyter notebook` e executar `pip install` e em seguida `jupyter notebook`.
Isso ira executar o Jupyter Notebook, e é possível examinar os resultados pelos arquivos correspondentes na pasta.

### Dados
Extrair arquivo `Data.tar.gz` para a pasta `Data/` para obter os dados básicos necessários para rodar os notebooks.
Novos dados podem ser obtidos ao rodar o programa para gerar novos resultados.

O arquivo pode ser obtido em [Data.tar.gz](https://drive.google.com/file/d/1JzvEEENyiN5h6VaU7gnQCzazBdwOmpOi/view?usp=share_link)
