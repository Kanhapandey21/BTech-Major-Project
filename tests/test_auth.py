# File: tests/test_auth.py
"""
Unit tests for src/auth.py
"""

import os
import tempfile
import unittest
from src.auth import (
    is_valid_google_email,
    normalize_phone_number,
    is_valid_phone_number,
    generate_otp,
    save_user_profile,
    get_user_profile,
)


class TestAuthEngine(unittest.TestCase):

    def test_valid_google_email_checks(self):
        """Should accept valid emails and reject malformed strings."""
        self.assertTrue(is_valid_google_email("gopal.pandey@gmail.com"))
        self.assertTrue(is_valid_google_email("student@oct.edu.in"))
        self.assertFalse(is_valid_google_email("not-an-email"))
        self.assertFalse(is_valid_google_email(""))

    def test_phone_number_normalization_and_validation(self):
        """Should normalize +91/spaces and validate 10-digit Indian mobile numbers."""
        self.assertEqual(normalize_phone_number("+91 98765-43210"), "9876543210")
        self.assertTrue(is_valid_phone_number("+91 98765 43210"))
        self.assertTrue(is_valid_phone_number("8765432109"))
        self.assertFalse(is_valid_phone_number("12345"))

    def test_generate_otp_returns_six_digits(self):
        """Should always generate a 6-digit numeric string."""
        otp = generate_otp()
        self.assertEqual(len(otp), 6)
        self.assertTrue(otp.isdigit())

    def test_save_and_get_user_profile(self):
        """Should persist user basic details to JSON and retrieve them by ID."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_db = os.path.join(temp_dir, "test_users.json")
            saved = save_user_profile(
                identifier="gopal@gmail.com",
                full_name="Gopal Krishna Pandey",
                role="AI & ML Student",
                organization="Oriental College of Technology",
                auth_method="Google ID",
                filepath=temp_db,
            )
            self.assertEqual(saved["initials"], "GK")

            loaded = get_user_profile("gopal@gmail.com", filepath=temp_db)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["full_name"], "Gopal Krishna Pandey")
            self.assertEqual(loaded["organization"], "Oriental College of Technology")


if __name__ == "__main__":
    unittest.main()