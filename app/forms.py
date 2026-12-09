from flask_wtf import FlaskForm
from flask_wtf.file import FileAllowed, FileRequired
from wtforms import StringField, PasswordField, SubmitField, TextAreaField, SelectField, DateField, IntegerField
from wtforms.validators import DataRequired, Email, Length, EqualTo, Optional, NumberRange, ValidationError
from app.models import User, Doctor


class LoginForm(FlaskForm):
    email = StringField("Email", validators=[DataRequired(), Email(), Length(max=255)])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=8, max=128)])
    submit = SubmitField("Sign in")


class RegisterPatientForm(FlaskForm):
    full_name = StringField("Full name", validators=[DataRequired(), Length(min=2, max=120)])
    email = StringField("Email", validators=[DataRequired(), Email(), Length(max=255)])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=12, max=128)])
    confirm_password = PasswordField("Confirm password", validators=[DataRequired(), EqualTo("password")])
    phone = StringField("Phone number", validators=[Optional(), Length(max=30)])
    date_of_birth = DateField("Date of birth", validators=[Optional()])
    gender = SelectField("Gender", choices=[("", "Select"), ("Female", "Female"), ("Male", "Male"), ("Non-binary", "Non-binary"), ("Prefer not to say", "Prefer not to say")], validators=[Optional()])
    address = TextAreaField("Address", validators=[Optional(), Length(max=500)])
    blood_group = SelectField("Blood group", choices=[("", "Unknown"), ("A+", "A+"), ("A-", "A-"), ("B+", "B+"), ("B-", "B-"), ("AB+", "AB+"), ("AB-", "AB-"), ("O+", "O+"), ("O-", "O-")], validators=[Optional()])
    submit = SubmitField("Create account")

    def validate_email(self, field):
        if User.query.filter_by(email=field.data.strip().lower()).first():
            raise ValidationError("An account already exists for this email.")


class DoctorForm(FlaskForm):
    full_name = StringField("Full name", validators=[DataRequired(), Length(min=2, max=120)])
    email = StringField("Email", validators=[DataRequired(), Email(), Length(max=255)])
    password = PasswordField("Temporary password", validators=[Optional(), Length(min=12, max=128)])
    phone = StringField("Phone number", validators=[Optional(), Length(max=30)])
    specialization = StringField("Specialization", validators=[DataRequired(), Length(max=120)])
    qualification = StringField("Qualification", validators=[DataRequired(), Length(max=200)])
    license_number = StringField("Medical license number", validators=[DataRequired(), Length(max=80)])
    department = StringField("Department", validators=[DataRequired(), Length(max=120)])
    experience_years = IntegerField("Years of experience", validators=[DataRequired(), NumberRange(min=0, max=80)])
    submit = SubmitField("Save doctor")


class ProfileForm(FlaskForm):
    full_name = StringField("Full name", validators=[DataRequired(), Length(min=2, max=120)])
    phone = StringField("Phone number", validators=[Optional(), Length(max=30)])
    address = TextAreaField("Address", validators=[Optional(), Length(max=500)])
    submit = SubmitField("Save changes")


class RecordUploadForm(FlaskForm):
    patient_id = IntegerField("Patient ID", validators=[DataRequired()])
    title = StringField("Title", validators=[DataRequired(), Length(min=2, max=200)])
    record_type = SelectField("Record type", choices=[
        ("Prescription", "Prescription"),
        ("Laboratory Report", "Laboratory Report"),
        ("Diagnosis Report", "Diagnosis Report"),
        ("Medical History", "Medical History"),
        ("Scan Report", "Scan Report"),
        ("Other", "Other"),
    ], validators=[DataRequired()])
    description = TextAreaField("Description", validators=[Optional(), Length(max=2000)])
    file = StringField("File")  # Actual upload is handled by route; this prevents strict form coupling
    submit = SubmitField("Upload record")
