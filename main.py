from langchain.chat_models import init_chat_model 
from langgraph.graph import StateGraph , END , START 
from typing import TypedDict 
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_tavily import TavilyResearch 
from dotenv import load_dotenv 

load_dotenv() 


class StatePipeline(TypedDict) : 
    raw_input : str
    generated_post : str 
    review_feedback : str 
    is_post_valid : bool 
    attempts : int 


model = init_chat_model(
    "groq:openai/gpt-oss-20b" ,
    max_retries=10, 
    timeout=120, 
    temperature=0.1 
)


search_tool = TavilyResearch(max_results=3) 
tools = [search_tool] 

model_with_tool = model.bind_tools(tools) 



def create_post_node(state : StatePipeline) : 
    """Generate linked in posts"""

    prompt = f"""
        You are an experienced LinkedIn content strategist
        and professional content writer.

        Your task is to generate or improve a high-quality,
        engaging and natural LinkedIn post.

        ORIGINAL USER INPUT:
        {state["raw_input"]}

        PREVIOUS GENERATED POST:
        {state.get("generated_post", "No previous post available")}

        REVIEW FEEDBACK:
        {state.get("review_feedback", "No review feedback available")}

        INSTRUCTIONS:

        1. Understand the user's original idea, intention
        and target audience.

        2. If this is the first generation, create a new post
        based on the original user input.

        3. If a previous post exists, improve it according
        to the review feedback.

        4. Fix the issues identified by the reviewer.
        Do not ignore any important feedback.

        5. Preserve the original meaning and intention
        of the user's input.

        6. Use Tavily search only when external research
        is genuinely required, such as current trends,
        recent news, statistics or factual verification.

        7. Never invent facts, statistics or personal experiences.

        8. Start with an interesting hook.

        9. Write in simple, natural and conversational English.

        10. Use short paragraphs and maintain a smooth flow.

        11. Avoid unnecessary fancy vocabulary and robotic language.

        12. Do not make every post sound motivational.

        13. Use emojis only when they naturally fit.

        14. End with a meaningful conclusion or relevant question
            when appropriate.

        15. Add 3-5 relevant hashtags.

        RESEARCH RULES:

        - Search only when necessary.
        - Use relevant and reliable information.
        - Do not include unrelated research.
        - Include source links if external research is used.

        OUTPUT RULES:

        - Return only the final LinkedIn post.
        - Do not explain the changes.
        - Do not include headings such as "Generated Post".
        - Do not mention the review feedback.
        - Maintain authenticity and professionalism.

        Generate the improved LinkedIn post now.
"""
    
    response = model_with_tool.invoke(prompt) 
    return {"generated_post" : response.content } 
 


def review_post_node(state : StatePipeline) : 
    """review the post and will return ACCEPTED or REJECTED"""
    
    prompt = f"""
        You are a strict and experienced LinkedIn content reviewer.

        Your task is to review the generated LinkedIn post.

        ORIGINAL USER INPUT:
        {state["raw_input"]}

        GENERATED LINKEDIN POST:
        {state["generated_post"]}

        Evaluate the post based on:

        1. Relevance to the original user input.
        2. Clarity and readability.
        3. Interesting hook and engagement.
        4. Proper paragraph structure.
        5. Natural and authentic writing.
        6. Accuracy of facts and information.
        7. Professionalism and LinkedIn suitability.
        8. Meaningful conclusion.

        DECISION RULES:

        If the post is good, meaningful, accurate and ready to publish:
        Return exactly:
        ACCEPTED

        If the post has significant issues and needs improvement:
        Return:
        REJECTED

        REVIEW FEEDBACK:
        If rejected, explain the specific problems and provide
        clear suggestions for improving the post.

        If accepted, do not provide any feedback.

        IMPORTANT OUTPUT FORMAT:

        First line must contain exactly one of:
        ACCEPTED
        REJECTED

        If ACCEPTED:
        Return only ACCEPTED.

        If REJECTED:
        Return REJECTED on the first line,
        followed by your detailed review feedback.

        Do not rewrite the LinkedIn post.
        Do not add any other text when accepted.
        """

    response = model.invoke(prompt) 

    review = response.content.strip()
    decision = review.splitlines()[0].strip().upper()

    if decision == "ACCEPTED":
        return {
            "is_post_valid": True,
            "review_feedback": "",
            "attempts": state["attempts"] + 1
        }
    elif decision == "REJECTED":
        feedback = "\n".join(review.splitlines()[1:]).strip()

        return {
            "is_post_valid": False,
            "review_feedback": feedback,
            "attempts": state["attempts"] + 1
        }
    else:
        return {
            "is_post_valid": False,
            "review_feedback": "Invalid reviewer response. Review the post again.",
            "attempts": state["attempts"] + 1
        }


def review_router(state: StatePipeline):

    if state["is_post_valid"]:
        return "accepted"

    if state["attempts"] >= 3:
        return "maximum_attempts"

    return "rejected"



builder = StateGraph(StatePipeline) 

builder.add_node("create_post" , create_post_node)
builder.add_node("review_post" , review_post_node) 

builder.add_edge(START , "create_post")
builder.add_edge("create_post" , "review_post") 

builder.add_conditional_edges("review_post" , review_router ,  {
        "accepted": END,
        "rejected": "create_post",
        "maximum_attempts": END
    }) 

app = builder.compile() 

result = app.invoke({
    "raw_input": "Write a LinkedIn post about learning LangGraph.",
    "generated_post": "",
    "review_feedback": "",
    "is_post_valid": False,
    "attempts": 0
})

print(result["generated_post"])