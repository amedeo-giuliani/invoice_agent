from pydantic import BaseModel, Field
from typing import TypedDict, List
from langchain_openai import ChatOpenAI
from db import create_tables, SessionLocal, Invoice as InvoiceDB
from langgraph.graph import StateGraph, START, END
import os
from dotenv import load_dotenv
import base64
import json

load_dotenv()

class Invoice(BaseModel):
    """Represents a single invoice with its extracted data."""
    invoice_number: str = Field(..., description="The unique identifier for the invoice.")
    date_of_issue: str = Field(..., description="The date the invoice was issued.")
    seller_name: str = Field(..., description="The name of the seller or company that issued the invoice.")
    seller_address: str = Field(..., description="The address of the seller.")
    client_name: str = Field(..., description="The name of the client or company the invoice is for.")
    client_address: str = Field(..., description="The address of the client.")
    line_items: List[dict] = Field(..., description="A list of line items, each with a description, quantity, unit price, and total.")
    net_worth: float = Field(..., description="The subtotal of the invoice before taxes and discounts.")
    vat: float = Field(..., description="The total tax amount.")
    gross_worth: float = Field(..., description="The total amount of the invoice.")


class AgentState(TypedDict):
    """Represents the state of the agent, holding the invoice data and any intermediate results."""
    invoice: Invoice
    validation_result: dict
    is_duplicate: bool
    error: str
    image_path: str


def extract_invoice_data(state: AgentState) -> dict:
    """
    Uses the VLM model to read invoice image and extract structured data.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        dict: The updated state with the extracted invoice data.
    """
    
    print("---EXTRACTING INVOICE DATA VIA VLM---")

    image_path = state["image_path"]

    if not image_path or not os.path.exists(image_path):
        print("ERROR: IMG NOT FOUND")
        return {"error": "Image file not found."}
    
    with open(image_path, "rb") as img:
        b64_img = base64.b64encode(img.read()).decode()

    messages = [
        {
            "role": "system",
            "content": prompt
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_img}"
                    }
                }
            ]
        }
    ]

    response = vlm.invoke(messages)
    raw = response.content

    try:
        data = json.loads(raw)
        invoice = Invoice(**data)
        return {"invoice": invoice}
    except Exception as e:
        print(raw)
        return {"error": f"Invalid or malformed JSON: {e}\nModel output: {raw}"} 


def validate_invoice_data(state: AgentState) -> dict:
    """
    Validates the extracted invoice data.
    
    Args:
        invoice (Invoice): The extracted invoice data.
    
    Returns:
        dict: A status message indicating success or failure.
    """
    print("---VALIDATING INVOICE DATA---")
    invoice = state["invoice"]
    print(invoice)
    net_worth = sum(item["net_worth"] for item in invoice.line_items)
    if net_worth != invoice.net_worth:
        return {"error": "Subtotal does not match the sum of the line items."}
    vat = round(invoice.net_worth * 0.1, 2)
    print(vat, invoice.vat)
    if vat != invoice.vat:
        return {"error": "Tax does not match the expected tax."}
    gross_worth = invoice.net_worth + invoice.vat
    if gross_worth != invoice.gross_worth:
        return {"error": "Total does not match the sum of the subtotal and tax."}
    print("Invoice data is valid.")
    return {"validation_result": {"status": "success"}}


def verify_duplicate_invoice(state: AgentState) -> bool:
    """
    Verifies if an invoice with the same number already exists in the database.
    
    Args:
        invoice_number (str): The invoice number to check.
        
    Returns:
        bool: True if a duplicate exists, False otherwise.
    """
    print("---VERIFYING DUPLICATE INVOICE---")
    invoice_number = state["invoice"].invoice_number
    db = SessionLocal()
    try:
        existing_invoice = db.query(InvoiceDB).filter(InvoiceDB.invoice_number == invoice_number).first()
        print("Invoice is duplicate:", existing_invoice is not None)
        return {"is_duplicate": existing_invoice is not None}
    finally:
        db.close()


def save_invoice_to_db(state: AgentState) -> dict:
    """
    Saves the validated invoice data to the database.
    
    Args:
        invoice (Invoice): The validated invoice data.
    
    Returns:
        dict: A status message indicating success or failure.
    """
    print("---SAVING INVOICE TO DATABASE---")
    invoice = state["invoice"]
    db = SessionLocal()
    try:
        db_invoice = InvoiceDB(**invoice.model_dump())
        db.add(db_invoice)
        db.commit()
        db.refresh(db_invoice)
        return {}
    finally:
        db.close()


def handle_error(state: AgentState):
    """
    Handles any errors that occur during the process.

    Args:
        state (AgentState): The current state of the agent.
    """
    print("---HANDLING ERROR---")
    error = state.get("error", "Unknown error")
    print(f"Error: {error}")
    return {}


def decide_after_validation(state: AgentState) -> str:
    """
    Decides the next step after validation based on the validation result.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        str: The next node to transition to.
    """
    validation_result = state.get("validation_result", {})
    if validation_result.get("status") == "success":
        return "verify_duplicate_invoice"
    else:
        return "handle_error"


def decide_after_duplicate_check(state: AgentState) -> str:
    """
    Decides the next step after duplicate check based on whether a duplicate was found.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        str: The next node to transition to.
    """
    is_duplicate = state.get("is_duplicate", None)
    if is_duplicate:
        return END
    else:
        return "save_invoice_to_db"


workflow = StateGraph(AgentState)
workflow.add_node("extract_invoice_data", extract_invoice_data)
workflow.add_node("validate_invoice_data", validate_invoice_data)
workflow.add_node("verify_duplicate_invoice", verify_duplicate_invoice)
workflow.add_node("save_invoice_to_db", save_invoice_to_db)
workflow.add_node("handle_error", handle_error)

workflow.add_edge(START, "extract_invoice_data")
workflow.add_edge("extract_invoice_data", "validate_invoice_data")

workflow.add_conditional_edges(
    "validate_invoice_data",
    decide_after_validation,
    {
        "handle_error": "handle_error",
        "verify_duplicate_invoice": "verify_duplicate_invoice"
    }
)

workflow.add_conditional_edges(
    "verify_duplicate_invoice",
    decide_after_duplicate_check,
    {
        END: END,
        "save_invoice_to_db": "save_invoice_to_db"
    }
)

workflow.add_edge("save_invoice_to_db", END)
workflow.add_edge("handle_error", END)

app = workflow.compile()

try:
    app.get_graph().print_ascii()
except Exception as e:
    print("Could not print graph:", e)


vlm = ChatOpenAI(
    model="nvidia/nemotron-nano-12b-v2-vl:free",
    temperature=0,
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.getenv("OPENROUTER_API_KEY")
)

prompt = """You are an invoice processing assistant.
Your task is to extract invoice data as structured JSON from images.
You MUST output ONLY a JSON object.
You MUST use EXACTLY the following keys and NOTHING ELSE.
Do NOT rename, rephrase, modify, translate, or invent any key.
Do NOT output additional fields.
Do NOT change casing.
If a value cannot be determined, set it to null. Do NOT invent values.

The JSON schema you MUST obey EXACTLY is:

{
"invoice_number": "string",
"date_of_issue": "string",
"seller_name": "string",
"seller_address": "string",
"client_name": "string",
"client_address": "string",
"line_items": [
{
"description": "string",
"quantity": number,
"net_price": number,
"net_worth": number,
"VAT": number,
"gross_worth": number
}
],
"net_worth": number,
"vat": number,
"gross_worth": number
}

ONLY read from the image the fields that are listed in the schema, DO NOT add extra keys or structures.

Return ONLY valid JSON. Never wrap it in code fences, markdown, explanations, or comments.
"""

if __name__ == "__main__":
    if not os.getenv("OPENROUTER_API_KEY") or not os.getenv("OPENROUTER_API_BASE"):
        raise ValueError("OPENAI_API_KEY and OPENAI_API_BASE environment variables must be set.")
    
    create_tables()

    image_path = "invoice.jpg"

    inputs = {"image_path": image_path}
    app.invoke(inputs)
