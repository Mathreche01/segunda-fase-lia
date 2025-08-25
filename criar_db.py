import requests
from bs4 import BeautifulSoup
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

def raspagem_sumulas(): 
    pagina = 10 
    sumulas = [] 
    
    while pagina <= 680: 
        url_base = (
            "https://scon.stj.jus.br/SCON/sumstj/toc.jsp?documentosSelecionadosParaPDF="
            f"&numDocsPagina=10&tipo_visualizacao=&data=&p=false&tipo=sumula&b=SUMU&i={pagina}&l=10&ordenacao=-%40NUM&operador=E"
        )
        response = requests.get(url_base) 
        site = BeautifulSoup(response.text, 'html.parser') 
        
        divs_sumulas = site.find_all('div', attrs={'class': 'gridSumula'})
        for div_sumula in divs_sumulas: 
            div_numero = div_sumula.find('div', attrs={'class' : 'blocoNumSumula'}) 
            span_numero = div_numero.find('span', attrs={'class' : 'numeroSumula'}) 

            div_texto = div_sumula.find('div', attrs={'class' : 'blocoVerbete'}) 
            div_link = div_texto.find('a') 
            span_titulo = div_link.find('span') 
            span_titulo.extract() 

            sumulas.append(
                Document(
                    page_content=div_link.get_text(strip=True).replace('\n', ' '),
                    metadata={"numero": span_numero.text}
                )
            )
        
        pagina += 10 
    
    return sumulas 

def vetorizar_chunks(chunks):
    Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")

def cria_db():
    chunks = raspagem_sumulas()
    vetorizar_chunks(chunks)

cria_db()