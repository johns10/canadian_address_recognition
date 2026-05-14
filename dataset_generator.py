import pandas as pd
import random
from faker import Faker

# Initialize Faker with Canadian locale
fake = Faker("en_CA")

# Define lists for Canadian provinces and territories
provinces = [
    "AB",
    "BC",
    "MB",
    "NB",
    "NL",
    "NS",
    "NT",
    "NU",
    "ON",
    "PE",
    "QC",
    "SK",
    "YT",
]

province_names = [
    "Alberta",
    "British Columbia",
    "Manitoba",
    "New Brunswick",
    "Newfoundland and Labrador",
    "Nova Scotia",
    "Northwest Territories",
    "Nunavut",
    "Ontario",
    "Prince Edward Island",
    "Quebec",
    "Saskatchewan",
    "Yukon",
]


# Function to generate a random Canadian address
def generate_canadian_address():
    building_name = fake.company() if random.random() < 0.3 else ""
    building_number = fake.building_number()
    street_name = fake.street_name()
    city = fake.city()
    province_index = random.randint(0, len(provinces) - 1)
    province = provinces[province_index]
    province_name = province_names[province_index]
    postal_code = fake.postcode()
    country = "Canada"

    # Construct full address
    address_parts = [
        part
        for part in [
            building_name,
            f"{building_number} {street_name}",
            city,
            f"{province} {postal_code}",
            country,
        ]
        if part
    ]
    full_address = ", ".join(address_parts)

    return {
        "Address": full_address,
        "Building_Name": building_name,
        "Building_Number": building_number,
        "Street_Name": street_name,
        "City": city,
        "Province": province,
        "Province_Name": province_name,
        "Postal_Code": postal_code,
        "Country": country,
    }


# Generate dataset
def generate_dataset(num_samples):
    data = [generate_canadian_address() for _ in range(num_samples)]
    return pd.DataFrame(data)


# Generate train and test datasets
train_samples = 1000
test_samples = 200

train_df = generate_dataset(train_samples)
test_df = generate_dataset(test_samples)

# Save datasets to CSV
train_df.to_csv("canadian-train-dataset.csv", index=False)
test_df.to_csv("canadian-test-dataset.csv", index=False)

print(f"Generated {train_samples} training samples and {test_samples} test samples.")
print("Datasets saved as 'canadian-train-dataset.csv' and 'canadian-test-dataset.csv'.")

# Display a few samples
print("\nSample addresses from the training dataset:")
print(train_df["Address"].head().to_string(index=False))
