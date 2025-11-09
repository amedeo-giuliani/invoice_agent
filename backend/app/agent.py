from pydantic import BaseModel, Field
from typing import TypedDict, List
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

from langchain_openai import ChatOpenAI
from db import create_tables, SessionLocal, Invoice as InvoiceDB
from langgraph.graph import StateGraph, START, END
import os
from dotenv import load_dotenv

load_dotenv()

class Invoice(BaseModel):
    """Represents a single invoice with its extracted data."""
    invoice_number: str = Field(..., description="The unique identifier for the invoice.")
    invoice_date: str = Field(..., description="The date the invoice was issued.")
    vendor_name: str = Field(..., description="The name of the vendor or company that issued the invoice.")
    vendor_address: str = Field(..., description="The address of the vendor.")
    customer_name: str = Field(..., description="The name of the customer or company the invoice is for.")
    customer_address: str = Field(..., description="The address of the customer.")
    line_items: List[dict] = Field(..., description="A list of line items, each with a description, quantity, unit price, and total.")
    subtotal: float = Field(..., description="The subtotal of the invoice before taxes and discounts.")
    tax: float = Field(..., description="The total tax amount.")
    total: float = Field(..., description="The total amount of the invoice.")


class AgentState(TypedDict):
    """Represents the state of the agent, holding the invoice data and any intermediate results."""
    invoice: Invoice
    validation_result: dict
    is_duplicate: bool
    error: str


def extract_invoice_data(state: AgentState) -> dict:
    """
    Extracts invoice data from an image or URL.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        dict: The updated state with the extracted invoice data.
    """
    # TODO: Implement the logic to call the multimodal model and extract the invoice data.
    # For now, we'll just return a dummy invoice.
    invoice = Invoice(
        invoice_number="123",
        invoice_date="2022-01-01",
        vendor_name="Vendor",
        vendor_address="123 Vendor St",
        customer_name="Customer",
        customer_address="456 Customer St",
        line_items=[
            {"description": "Item 1", "quantity": 1, "unit_price": 10, "total": 10},
            {"description": "Item 2", "quantity": 2, "unit_price": 5, "total": 10},
        ],
        subtotal=20,
        tax=2,
        total=22,
    )
    return {"invoice": invoice}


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
    subtotal = sum(item["total"] for item in invoice.line_items)
    if subtotal != invoice.subtotal:
        return {"error": "Subtotal does not match the sum of the line items."}
    tax = invoice.subtotal * 0.1  # Assuming a 10% tax rate for now
    if tax != invoice.tax:
        return {"error": "Tax does not match the expected tax."}
    total = invoice.subtotal + invoice.tax
    if total != invoice.total:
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


llm = ChatOpenAI(
    model="nvidia/nemotron-nano-12b-v2-vl:free",
    temperature=0,
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.getenv("OPENROUTER_API_KEY")
)

prompt = ChatPromptTemplate.from_template("""You are an invoice processing assistant.
Your task is to extract invoice data as structured JSON from images or URLs.
The JSON must conform to the following schema:
```json{
  "invoice_number": "string",
  "invoice_date": "string",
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
  "subtotal": number,
  "tax": number,
  "total": number
}```
You have access to the following tools:
{tools}
Use the tools as needed to complete your task.
""")

if __name__ == "__main__":
    if not os.getenv("OPENROUTER_API_KEY") or not os.getenv("OPENROUTER_API_BASE"):
        raise ValueError("OPENAI_API_KEY and OPENAI_API_BASE environment variables must be set.")
    
    create_tables()

    inputs = {}
    app.invoke(inputs)
    
    image_path = "invoice.jpg"
